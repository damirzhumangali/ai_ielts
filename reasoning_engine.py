"""Analytical reasoning, Python AST bug inspection, and thought-tag filtering for Sam."""
import ast
import re

_BUILTIN_NAMES = frozenset({
    "list", "dict", "set", "tuple", "str", "int", "float", "bool",
    "id", "len", "sum", "min", "max", "type", "input", "open", "file", "object",
})
_DEEP_THINKING_RE = re.compile(
    r"(?:"
    r"```|`[^`]+`|\b(?:async\s+def|def)\s+[A-Za-z_]\w*\s*\(|\bclass\s+[A-Za-z_]\w*\s*[:(]|\blambda\s+[\w,\s*]+:"
    r"|\b(?:riddle|puzzle|trick|paradox|deduce|mislabeled|liar|knight|probability|equation|"
    r"doubles?|half\s+full|overtak\w+|all\s+except|how\s+much\s+dirt|machines?\s+make|"
    r"find\s+(?:all\s+)?(?:the\s+)?(?:bugs?|errors?)|debug|why\s+does\b.*\bfail|"
    r"together\s+cost|more\s+than|less\s+than|older\s+than|younger\s+than|how\s+many\s+(?:remain|left|fingers))\b"
    r"|(?:загадк|головолом|логик|подвох|ловушк|этикетк|ящик\w*|лжец|рыцар|переправ|пальц|"
    r"удваива|вдвое|половину|обгоня|на\s+каком\s+месте|все[,\s]+кроме|убежал|яме|кубическ|детал\w*|машин\w*|"
    r"вместе\s+сто[яи]|дороже\s+на|дешевле\s+на|старше\s+на|младше\s+на|во\s+сколько\s+раз|"
    r"через\s+\d+\s+лет|вероятност|уравнен|сколько\s+(?:всего|осталось|нужно|минимально|минут)|"
    r"кто\s+(?:выше|ниже|старше|младше|быстрее|первый|последний|прав|лж[её]т|виноват)|"
    r"как\s+точно\s+определить|хватит\ли|успеет\s+ли|"
    r"найди\s+(?:все\s+)?(?:ошибк|баг)|в\s+ч[её]м\s+(?:ошибка|подвох|баг|проблема)|почему\s+.*\s+не\s+работа)"
    r")",
    re.IGNORECASE,
)
_NATIVE_THINK_MODELS = ("qwen3", "deepseek-r1", "qwq", "gpt-oss")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_CRITIQUE_TRIGGER_RE = re.compile(
    r"(?:невозможно|не\s+хватает\s+данных|задача\s+не\s+имеет\s+решения|нельзя\s+однозначно|нельзя\s+определить|"
    r"impossible|cannot\s+be\s+determined|not\s+enough\s+information|no\s+solution)",
    re.IGNORECASE,
)

_THINK_SYSTEM = {
    "en": (
        "You are a hidden System-2 reasoning module. Start straight at 1), up to 10 concise lines:\n"
        "1) TRAP & INVARIANTS: spot any intuition trap (parallel vs serial work rate, doubling steps back from the end, overtaking 2nd place = taking 2nd place, empty hole has 0 dirt, 'all except K' leaves K, folded/hidden objects stay physically present, false labels forbid matching box contents).\n"
        "2) STRICT STEP-BY-STEP PROOF: introduce x for equations or test EACH distinct choice branch (if one choice is ambiguous or matches a forbidden label, reject it and test the next).\n"
        "3) CONSISTENCY CHECK & VERDICT: verify step 2 does NOT contradict step 1, and write the exact 1-2 line conclusion."
    ),
    "ru": (
        "Ты скрытый модуль строгого мышления (System-2). Начинай сразу с 1), без воды, до 10 коротких строк:\n"
        "1) ЛОВУШКА И ИНВАРИАНТЫ: найди интуитивный подвох (параллельная работа машин; удвоение с конца; обгон 2-го даёт 2-е место; в пустой яме 0 земли; «все кроме K» -> K; согнутые/спрятанные предметы физически сохраняются; ложная этикетка запрещает совпадение с содержимым).\n"
        "2) СТРОГИЙ РАСЧЁТ / ПЕРЕБОР: введи x для уравнения или проверь КАЖДЫЙ вариант выбора по очереди (если выбор даёт противоречие или неоднозначность, отбрось его и проверь другой).\n"
        "3) СВЕРКА И ИТОГ: убедись, что вывод не противоречит шагу 1, и запиши 1–2 точные строки ответа."
    ),
}
_CRITIQUE_PROMPT = {
    "en": "Your draft hit a contradiction or dead end against the problem's constraints. Reject that flawed branch, test the alternative choice cleanly from scratch, make sure numbers match step 1, and state the final 2-line conclusion.",
    "ru": "В черновике возникло логическое противоречие с условием или между шагом 1 и расчётом. Отбрось ошибочную ветку, проверь альтернативный вариант с нуля по всем условиям, проверь арифметику и запиши чистый 2-строчный вывод.",
}


def needs_deep_thinking(text):
    """Return True when the prompt benefits from explicit analytical thinking and verification."""
    clean = (text or "").strip()
    if not clean:
        return False
    return bool(_DEEP_THINKING_RE.search(clean))


def supports_native_think(model_name):
    """Return True for Ollama model families that accept native `think: true` reasoning traces."""
    lower = (model_name or "").lower()
    return any(prefix in lower for prefix in _NATIVE_THINK_MODELS)


def _extract_python_blocks(text):
    fenced = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        return fenced
    inline = re.search(r"(?:^|\n)((?:async\s+def|def|class|for|while)\s+[\s\S]+)", text)
    return [inline.group(1)] if inline else []


def _loop_sequence_name(node):
    if isinstance(node.iter, ast.Name):
        return node.iter.id
    if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and node.iter.args:
        bound = node.iter.args[0]
        if isinstance(bound, ast.Call) and isinstance(bound.func, ast.Name) and bound.func.id == "len" and bound.args:
            if isinstance(bound.args[0], ast.Name):
                return bound.args[0].id
    return None


def _is_range_len_loop(node):
    if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and node.iter.args:
        bound = node.iter.args[0]
        return isinstance(bound, ast.Call) and isinstance(bound.func, ast.Name) and bound.func.id == "len"
    return False


def _inspect_function(node, findings):
    all_defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
    for default in all_defaults:
        mutable_name = None
        if isinstance(default, (ast.List, ast.Dict, ast.Set)):
            mutable_name = type(default).__name__.lower()
        elif isinstance(default, ast.Call) and isinstance(default.func, ast.Name) and default.func.id in ("list", "dict", "set"):
            mutable_name = default.func.id
        if mutable_name:
            findings.append(
                f"Line {node.lineno} `def {node.name}`: mutable default `{mutable_name}` is created once at function definition and shared across calls without an explicit argument (use `None`)."
            )
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
        if arg.arg in _BUILTIN_NAMES:
            findings.append(f"Line {node.lineno}: parameter `{arg.arg}` shadows Python built-in `{arg.arg}`.")


def _inspect_for_loop(node, findings):
    seq = _loop_sequence_name(node)
    if seq:
        uses_range_len = _is_range_len_loop(node)
        has_index_lookup = any(
            isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id == seq
            and isinstance(getattr(sub, "ctx", None), ast.Load)
            for sub in ast.walk(node)
        )
        mutated = False
        for sub in ast.walk(node):
            if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name) and sub.func.value.id == seq
                    and sub.func.attr in ("pop", "remove", "clear", "insert")):
                mutated = True
                extra = " and raises `IndexError` once `i >= len(...)` during subsequent indexing" if uses_range_len and has_index_lookup else ""
                findings.append(
                    f"Line {sub.lineno}: calling `{seq}.{sub.func.attr}()` while iterating over `{seq}` mutates its length and shifts indices (skips items{extra})."
                )
            elif isinstance(sub, ast.Delete):
                for target in sub.targets:
                    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == seq:
                        mutated = True
                        findings.append(f"Line {sub.lineno}: deleting from `{seq}` while iterating shifts indices and risks skipping elements or `IndexError`.")
        if mutated and uses_range_len:
            findings.append(f"Line {node.lineno}: `range(len({seq}))` captures the initial length once, so shrinking `{seq}` leaves trailing indices out of range.")

    if isinstance(node.target, ast.Name):
        loop_var = node.target.id
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Lambda, ast.FunctionDef)):
                refs = any(isinstance(inner, ast.Name) and inner.id == loop_var for inner in ast.walk(sub))
                if refs:
                    findings.append(f"Line {sub.lineno}: closure captures loop variable `{loop_var}` by reference (late binding); bind default value `{loop_var}={loop_var}` if needed per iteration.")


def _inspect_misc(node, findings):
    if isinstance(node, ast.Compare):
        for op, right in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(right, ast.Constant) and right.value is None:
                findings.append(f"Line {node.lineno}: compare to `None` with `is` / `is not` instead of `==` / `!=`.")
            elif isinstance(op, (ast.Is, ast.IsNot)) and isinstance(right, ast.Constant) and isinstance(right.value, (int, str, float, bytes)):
                findings.append(f"Line {node.lineno}: comparing literal value with `is` checks identity instead of `==` equality.")
    elif isinstance(node, ast.ExceptHandler) and node.type is None:
        findings.append(f"Line {node.lineno}: bare `except:` catches `KeyboardInterrupt` and `SystemExit`; catch specific exceptions (e.g., `Exception`).")


def analyze_python_ast(text):
    """Statically inspect pasted Python snippets with `ast.parse` without executing user code."""
    blocks = _extract_python_blocks(text or "")
    if not blocks:
        return []
    findings = []
    for code in blocks[:3]:
        try:
            tree = ast.parse(code)
        except SyntaxError as err:
            findings.append(f"SyntaxError at line {err.lineno}: {err.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _inspect_function(node, findings)
            elif isinstance(node, ast.For):
                _inspect_for_loop(node, findings)
            else:
                _inspect_misc(node, findings)
    return list(dict.fromkeys(findings))[:8]


def thinking_messages(text, *, language="ru", ast_notes=(), history=()):
    """Build compact messages for the hidden verification/reasoning pass."""
    lang = "en" if language == "en" else "ru"
    msgs = [{"role": "system", "content": _THINK_SYSTEM[lang]}]
    for item in (history or ())[-4:]:
        role = item.get("role")
        body = (item.get("text") or "").strip()
        if role in ("user", "assistant") and body:
            msgs.append({"role": role, "content": body[:600]})
    user_body = text.strip()
    if ast_notes:
        label = "Verified Python AST static facts (ground truth):" if lang == "en" else "Точные факты статического разбора Python AST:"
        user_body += f"\n\n[{label}]\n- " + "\n- ".join(ast_notes)
    msgs.append({"role": "user", "content": user_body})
    return msgs


def _has_internal_contradiction(user_text, draft):
    """Detect dead ends, self-contradictory conservation subtraction, or false-label collisions."""
    if not draft:
        return False
    if _CRITIQUE_TRIGGER_RE.search(draft):
        return True
    low_d = draft.lower()
    if re.search(r"не\s+(?:меняет|исчеза|влияет|удаля)", low_d) and re.search(r"(?:10|\d)\s*-\s*[1-9]", low_d):
        return True
    low_q = (user_text or "").lower()
    if re.search(r"(?:этикет\w*.{0,30}(?:лож|не\s*верн|ошибоч)|(?:лож\w*|не\s*верн\w*|ошибоч\w*).{0,20}этикет|mislabeled|all labels are wrong)", low_q):
        if re.search(r"ящик\s*['\"«]?яблок\w*['\"»]?[^\n.]{0,50}содержит\s*(?:только\s+)?яблок", low_d):
            return True
        if re.search(r"ящик\s*['\"«]?апельсин\w*['\"»]?[^\n.]{0,50}содержит\s*(?:только\s+)?апельсин", low_d):
            return True
    return False


def run_thinking_pass(text, *, language, post_fn, history=None, ast_notes=()):
    """Run low-temperature silent reasoning with targeted contradiction repair."""
    lang = "en" if language == "en" else "ru"
    msgs = thinking_messages(text, language=lang, ast_notes=ast_notes, history=history)
    body = post_fn(
        msgs, timeout=28, response_format=None, temperature=0.12,
        num_ctx=3072, num_predict=540, repeat_penalty=1.05,
    )
    if not body or not isinstance(body.get("message"), dict):
        return ""
    msg = body["message"]
    content = (msg.get("thinking") or "").strip()
    raw = (msg.get("content") or "").strip()
    if raw:
        untagged = re.sub(r"</?think>", "", raw, flags=re.IGNORECASE).strip()
        content = f"{content}\n{untagged}".strip() if content else untagged
    if _has_internal_contradiction(text, content):
        retry_msgs = [*msgs, {"role": "assistant", "content": content}, {"role": "user", "content": _CRITIQUE_PROMPT[lang]}]
        retry_body = post_fn(
            retry_msgs, timeout=20, response_format=None, temperature=0.1,
            num_ctx=3072, num_predict=420, repeat_penalty=1.05,
        )
        if retry_body and isinstance(retry_body.get("message"), dict):
            retry_raw = (retry_body["message"].get("content") or "").strip()
            clean_retry = re.sub(r"</?think>", "", retry_raw, flags=re.IGNORECASE).strip()
            if clean_retry:
                content = clean_retry
    return content[:1600].strip()


def format_thought_context(thought_notes, ast_notes, language="ru", trace_notes=()):
    """Format AST findings, sandbox execution proof, and reasoning draft for final generation."""
    parts = []
    if ast_notes:
        head = "VERIFIED PYTHON AST FACTS (use accurately; do not invent contradictory output):" if language == "en" else "ТОЧНЫЕ ФАКТЫ PYTHON AST (опирайся строго на них и не выдумывай противоречащий вывод кода):"
        parts.append(head + "\n- " + "\n- ".join(ast_notes))
    if trace_notes:
        head = "OBSERVED SANDBOX EXECUTION TRACE (actual runtime behavior on sample inputs — quote only real outcomes):" if language == "en" else "ФАКТИЧЕСКАЯ ТРАССИРОВКА В ПЕСОЧНИЦЕ PYTHON (реальное поведение на тестовом вводе — не придумывай другой вывод):"
        parts.append(head + "\n- " + "\n- ".join(trace_notes))
    if thought_notes:
        head = "INTERNAL VERIFIED REASONING DRAFT (use its verified logic and double-check every constraint; never mention this draft to the user):" if language == "en" else "ВНУТРЕННИЙ ПРОВЕРЕННЫЙ РАЗБОР (используй его выводы, перепроверяя каждое условие задачи; никогда не упоминай про черновик/модуль):"
        parts.append(head + "\n" + thought_notes)
    return "\n\n".join(parts)


_SANDBOX_DISALLOWED_NODES = (
    ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
    ast.AsyncFor, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.ClassDef, ast.Try,
)
_SAFE_METHODS = frozenset({
    "append", "pop", "insert", "remove", "clear", "extend", "sort", "reverse", "copy", "count", "index",
    "get", "keys", "values", "items", "update", "setdefault", "add", "discard",
    "lower", "upper", "strip", "lstrip", "rstrip", "split", "join", "replace", "startswith", "endswith",
    "isalnum", "isalpha", "isdigit",
})


class _SafeAstValidator(ast.NodeVisitor):
    def generic_visit(self, node):
        if isinstance(node, _SANDBOX_DISALLOWED_NODES):
            raise ValueError(f"Disallowed node: {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node):
        if node.id.startswith("_"):
            raise ValueError("Disallowed underscore identifier")

    def visit_Attribute(self, node):
        if node.attr.startswith("_") or node.attr not in _SAFE_METHODS:
            raise ValueError(f"Disallowed attribute: {node.attr}")
        self.visit(node.value)

    def visit_FunctionDef(self, node):
        if node.decorator_list:
            raise ValueError("Disallowed decorator")
        self.generic_visit(node)

    def visit_Pow(self, node):
        pass

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            if isinstance(node.right.value, (int, float)) and abs(node.right.value) > 20:
                raise ValueError("Exponent too large")
        self.generic_visit(node)


class _LoopGuardError(RuntimeError):
    pass


class _LoopGuardTransformer(ast.NodeTransformer):
    def _tick_stmt(self):
        return ast.Expr(value=ast.Call(func=ast.Name(id="_tick", ctx=ast.Load()), args=[], keywords=[]))

    def visit_For(self, node):
        self.generic_visit(node)
        node.body = [self._tick_stmt(), *node.body]
        return node

    def visit_While(self, node):
        self.generic_visit(node)
        node.body = [self._tick_stmt(), *node.body]
        return node


def _safe_range(*args):
    r = range(*args)
    if len(r) > 200:
        raise _LoopGuardError("range limit exceeded")
    return r


def _sandbox_builtins(counter):
    def _tick():
        counter[0] += 1
        if counter[0] > 200:
            raise _LoopGuardError("step limit exceeded (possible infinite loop)")

    return {
        "__builtins__": {
            "len": len, "sum": sum, "min": min, "max": max, "abs": abs, "round": round,
            "sorted": sorted, "all": all, "any": any, "range": _safe_range,
            "enumerate": enumerate, "zip": zip, "int": int, "float": float, "bool": bool,
            "str": str, "list": list, "dict": dict, "set": set, "tuple": tuple,
        },
        "_tick": _tick,
    }


def _sample_arg_for(name):
    low = name.lower()
    if any(k in low for k in ("name", "item", "word", "user", "arr", "lst", "list", "nums", "seq", "val")):
        return [1, 2, 3] if any(k in low for k in ("num", "digit", "int")) else ["a", "b", "c"]
    if any(k in low for k in ("text", "str", "msg", "line", "query")):
        return "racecar"
    return 4


def _snapshot(val):
    if isinstance(val, list):
        return list(val)
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, set):
        return set(val)
    return val


def trace_python_sandbox(text):
    """Safely dry-run the first pure Python function in `text` inside a strict AST sandbox."""
    for code in _extract_python_blocks(text or "")[:2]:
        try:
            tree = ast.parse(code)
            _SafeAstValidator().visit(tree)
            funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
            if not funcs:
                continue
            target = funcs[0]
            required = len(target.args.args) - len(target.args.defaults)
            if target.args.kwonlyargs or target.args.vararg or target.args.kwarg or required > 3 or required < 0:
                continue
            guarded = _LoopGuardTransformer().visit(ast.fix_missing_locations(tree))
            ast.fix_missing_locations(guarded)
            counter = [0]
            env = _sandbox_builtins(counter)
            exec(compile(guarded, "<sandbox>", "exec"), env, env)
            fn = env.get(target.name)
            if not callable(fn):
                continue

            arg_names = [a.arg for a in target.args.args[:required]]
            samples = [_sample_arg_for(name) for name in arg_names]
            before = [_snapshot(val) for val in samples]
            traces = []
            try:
                res1 = fn(*samples)
                traces.append(f"Test `{target.name}({', '.join(repr(x) for x in before)})` returned `{repr(res1)[:120]}`.")
                for name, orig, now in zip(arg_names, before, samples):
                    if orig != now:
                        traces.append(f"Input `{name}` was mutated in-place from `{repr(orig)}` to `{repr(now)}`.")
                if target.args.defaults and len(target.args.args) > required:
                    second = [_sample_arg_for(name) for name in arg_names]
                    res2 = fn(*second)
                    if res1 != res2 or second == before:
                        traces.append(f"2nd call `{target.name}({', '.join(repr(x) for x in second)})` returned `{repr(res2)[:120]}` (showing default-argument reuse).")
            except _LoopGuardError as err:
                traces.append(f"Test `{target.name}({', '.join(repr(x) for x in before)})` hit `{err}`.")
            except Exception as exc:
                traces.append(f"Test `{target.name}({', '.join(repr(x) for x in before)})` raised `{type(exc).__name__}: {exc}`.")
                for name, orig, now in zip(arg_names, before, samples):
                    if orig != now:
                        traces.append(f"Before error, input `{name}` was mutated from `{repr(orig)}` to `{repr(now)}`.")
            return traces[:4]
        except Exception:
            continue
    return []


def strip_thought_blocks(text):
    """Strip any `<think>...</think>` blocks or stray closing tags from final model output."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = re.sub(r"<think>[\s\S]*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


class ThinkStreamFilter:
    """Strip `<think>...</think>` blocks safely across arbitrary streaming token boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self):
        self._in_think = False
        self._buf = ""
        self._trimmed_leading = False

    def feed(self, chunk, *, final=False):
        if chunk:
            self._buf += chunk
        out = []
        while self._buf:
            if self._in_think:
                idx = self._buf.lower().find(self._CLOSE)
                if idx == -1:
                    keep = len(self._CLOSE) - 1
                    if len(self._buf) > keep and not final:
                        self._buf = self._buf[-keep:]
                    elif final:
                        self._buf = ""
                    break
                self._buf = self._buf[idx + len(self._CLOSE):]
                self._in_think = False
                self._trimmed_leading = False
                continue
            idx = self._buf.lower().find(self._OPEN)
            if idx != -1:
                head = self._buf[:idx]
                if head:
                    out.append(self._emit_head(head))
                self._buf = self._buf[idx + len(self._OPEN):]
                self._in_think = True
                continue
            if final:
                out.append(self._emit_head(self._buf))
                self._buf = ""
                break
            hold = _trailing_partial_tag(self._buf, self._OPEN)
            if hold:
                head = self._buf[:-hold]
                if head:
                    out.append(self._emit_head(head))
                self._buf = self._buf[-hold:]
            else:
                out.append(self._emit_head(self._buf))
                self._buf = ""
            break
        return "".join(out)

    def _emit_head(self, text):
        if not self._trimmed_leading:
            stripped = text.lstrip()
            if not stripped:
                return ""
            self._trimmed_leading = True
            return stripped
        return text


def _trailing_partial_tag(text, tag):
    lower = text.lower()
    for size in range(min(len(tag) - 1, len(lower)), 0, -1):
        if lower.endswith(tag[:size]):
            return size
    return 0
