"""OpenAI-compatible chat-completions translator for manga text.

One request per page: a JSON object {id: source} -> {id: translation}.
Config: api_base (e.g. https://api.openai.com/v1), api_key, model.
Results are cached by (model, target_lang, source) to a JSON file.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "你是一名专业的漫画翻译。用户会给你一个 JSON 对象，键是编号，值是漫画里的原文"
    "（通常是日文或英文，可能被拆成多行或分栏）。请把每一条翻译成{lang_name}。\n"
    "要求：\n"
    "1. 保持原文的语气、口吻、敬语/粗鲁程度和人物称呼；保留人名、专有名词。\n"
    "2. 口语按中文习惯改写，自然简洁，符合气泡大小；不要逐字硬译。\n"
    "3. 每条译文合并成一个字符串，不含换行；不要添加解释、注释或原文没有的内容。\n"
    "4. 只输出一个合法的 JSON 对象，键与输入完全相同，值为译文字符串（不要 markdown 代码块）。"
)
LANG_NAMES = {"zh": "简体中文", "zh-cn": "简体中文", "zh-hans": "简体中文"}


class TranslateError(RuntimeError):
    pass


_ENV_REF = re.compile(r"^\$(?:env:)?\{?([A-Za-z_][A-Za-z0-9_]*)\}?$", re.IGNORECASE)


def env_ref_name(value):
    """If ``value`` is an env reference like ``$VAR`` / ``${VAR}`` / ``$env:VAR``
    return the variable name, else None."""
    if not isinstance(value, str):
        return None
    m = _ENV_REF.match(value.strip())
    return m.group(1) if m else None


def expand_env_ref(value):
    """Resolve a whole-string env reference to ``os.environ[name]`` ('' if
    unset); any other string is returned unchanged.  Lets config.json hold
    ``"api_key": "${DSKEY}"`` instead of a literal key."""
    name = env_ref_name(value)
    if name is None:
        return value
    return os.environ.get(name, "")


def _parse_json_object(content):
    """Extract a JSON object from model output (tolerates markdown fences)."""
    if not isinstance(content, str):
        raise TranslateError("empty response")
    s = content.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.S)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception:
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            raise TranslateError(f"no JSON object in response: {s[:200]!r}")
        obj = json.loads(s[a:b + 1])
    if not isinstance(obj, dict):
        raise TranslateError("response JSON is not an object")
    return obj


class Translator:
    def __init__(self, api_base, api_key, model, *, temperature=0.3, timeout=180,
                 target_lang="zh", glossary=None, cache_path=None, max_retries=2):
        self.api_base = (api_base or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.temperature = temperature
        self.timeout = timeout
        self.target_lang = (target_lang or "zh").lower()
        self.glossary = dict(glossary or {})
        self.cache_path = cache_path
        self.max_retries = max_retries
        self._cache = {}
        if cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self._cache = json.load(f)
            except Exception:
                self._cache = {}

    # ---- config -----------------------------------------------------------

    @property
    def endpoint(self):
        base = self.api_base
        if not base:
            raise TranslateError("api_base is not configured")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _lang_name(self):
        return LANG_NAMES.get(self.target_lang, "简体中文")

    # ---- cache ------------------------------------------------------------

    def _cache_key(self, src):
        return f"{self.model}\t{self.target_lang}\t{src}"

    def _save_cache(self):
        if not self.cache_path:
            return
        try:
            d = os.path.dirname(os.path.abspath(self.cache_path))
            os.makedirs(d, exist_ok=True)
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, ensure_ascii=False, indent=1)
            os.replace(tmp, self.cache_path)
        except Exception:
            pass

    # ---- HTTP -------------------------------------------------------------

    def _chat(self, messages, *, temperature=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "stream": False,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise TranslateError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise TranslateError(f"request failed: {e}") from e
        try:
            js = json.loads(body)
            return js["choices"][0]["message"]["content"]
        except Exception as e:
            raise TranslateError(f"bad API response: {body[:300]!r}") from e

    # ---- public -----------------------------------------------------------

    def translate(self, items):
        """items: list of (id, source_text) -> dict {id: translation}."""
        items = [(int(i), str(s)) for i, s in items if str(s).strip()]
        out = {}
        todo = []
        for i, src in items:
            hit = self._cache.get(self._cache_key(src))
            if hit:
                out[i] = hit
            else:
                todo.append((i, src))
        if not todo:
            return out

        system = SYSTEM_PROMPT.format(lang_name=self._lang_name())
        if self.glossary:
            lines = ["", "术语表（原文 -> 译法）："]
            lines += [f"- {k} -> {v}" for k, v in self.glossary.items()]
            system += "\n" + "\n".join(lines)

        obj = {str(i): src for i, src in todo}
        user = json.dumps(obj, ensure_ascii=False, indent=1)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        parsed = {}
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                content = self._chat(messages, temperature=0.2 if attempt else None)
                parsed = _parse_json_object(content)
                if any(str(i) in parsed for i, _ in todo):
                    break
                raise TranslateError("response JSON has none of the requested ids")
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.6 * (attempt + 1))
                    messages[-1] = {"role": "user", "content":
                                    user + "\n\n注意：只输出纯 JSON 对象，不要代码块或额外文字。"}

        for i, src in todo:
            val = parsed.get(str(i))
            if isinstance(val, str) and val.strip():
                dst = val.strip().replace("\r", "").replace("\n", "")
                out[i] = dst
                self._cache[self._cache_key(src)] = dst
        # whatever is still missing: ask individually (cheap, tolerant)
        for i, src in todo:
            if i in out:
                continue
            try:
                content = self._chat([
                    {"role": "system", "content":
                        f"把下面的漫画台词翻译成{self._lang_name()}，保持语气，只输出译文，不要解释。"},
                    {"role": "user", "content": src},
                ])
                dst = content.strip().strip('"').strip("“”").replace("\n", "")
                if dst:
                    out[i] = dst
                    self._cache[self._cache_key(src)] = dst
            except Exception as e:
                last_err = e
        if out:
            self._save_cache()
        elif last_err is not None:
            raise TranslateError(str(last_err))
        return out
