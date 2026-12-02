import unittest

import coach_language
import reasoning_engine


class ReasoningEngineTests(unittest.TestCase):
    def test_needs_deep_thinking_targets_logic_math_bugs_and_riddles(self):
        for query in (
            "Мяч и бита вместе стоят 110 рублей. Бита на 100 рублей дороже мяча.",
            "5 машин за 5 минут делают 5 деталей. Сколько минут понадобится 100 машинам?",
            "В пруду растёт кувшинка и каждый день удваивается по площади.",
            "Ты участвуешь в забеге и обгоняешь бегуна на втором месте.",
            "Сколько кубических метров земли в яме глубиной 3 м?",
            "У фермера было 17 овец. Все, кроме 9, убежали.",
            "У тебя есть 3 ящика с ошибочными этикетками.",
            "Найди все баги в коде:\ndef foo(x=[]):\n    return x",
            "Сколько у тебя пальцев, если два согнул?",
            "Find all bugs in this function and debug it.",
        ):
            self.assertTrue(reasoning_engine.needs_deep_thinking(query), msg=query)

        for casual in ("привет!", "как дела?", "скажи 300", "расскажи шутку", "Когда лучше выбрать SQLite, а когда PostgreSQL?"):
            self.assertFalse(reasoning_engine.needs_deep_thinking(casual), msg=casual)

    def test_turn_language_ignores_fenced_code_blocks_on_russian_bug_questions(self):
        ru_code_q = "Найди все баги в коде:\n```python\ndef add_users(names, target=[]):\n    return target\n```"
        en_code_q = "Find all bugs in this function:\n```python\ndef add_users(names, target=[]):\n    return target\n```"
        self.assertEqual(coach_language.turn_language(ru_code_q, "ru"), "ru")
        self.assertEqual(coach_language.turn_language(en_code_q, "ru"), "en")

    def test_analyze_python_ast_catches_real_bugs_without_executing_code(self):
        code = (
            "```python\n"
            "def add_users(names, target=[]):\n"
            "    for i in range(len(names)):\n"
            "        if i % 2 == 0:\n"
            "            names.pop(i)\n"
            "        target.append(names[i])\n"
            "    return target\n"
            "```"
        )
        notes = reasoning_engine.analyze_python_ast(code)
        joined = "\n".join(notes)
        self.assertIn("mutable default `list`", joined)
        self.assertIn("calling `names.pop()` while iterating", joined)
        self.assertIn("IndexError", joined)
        self.assertIn("`range(len(names))`", joined)

        late = reasoning_engine.analyze_python_ast("funcs = [lambda: i for i in range(3)]\nfor x in items:\n    funcs.append(lambda: x)")
        self.assertTrue(any("late binding" in item for item in late))

        bad_syntax = reasoning_engine.analyze_python_ast("```python\ndef broken(:\n    pass\n```")
        self.assertTrue(any("SyntaxError" in item for item in bad_syntax))

        # Malicious runtime calls are never executed by static AST parsing.
        safe = reasoning_engine.analyze_python_ast("```python\nraise SystemExit(99)\n```")
        self.assertEqual(safe, [])

    def test_strip_thought_blocks_and_stream_filter_handle_chunk_splits(self):
        self.assertEqual(
            reasoning_engine.strip_thought_blocks("<think>step 1\nstep 2</think>\n\n5 рублей."),
            "5 рублей.",
        )
        self.assertEqual(
            reasoning_engine.strip_thought_blocks("частичный вывод</think> Чистый итог."),
            "Чистый итог.",
        )

        flt = reasoning_engine.ThinkStreamFilter()
        chunks = ["<thi", "nk>x + (x + 100) = 110\n", "x = 5</th", "ink>\n\nОтвет: ", "5 рублей."]
        emitted = [flt.feed(ch, final=False) for ch in chunks]
        emitted.append(flt.feed("", final=True))
        self.assertEqual("".join(emitted), "Ответ: 5 рублей.")

    def test_native_think_detection_and_run_thinking_pass(self):
        self.assertTrue(reasoning_engine.supports_native_think("qwen3:4b"))
        self.assertTrue(reasoning_engine.supports_native_think("deepseek-r1:8b"))
        self.assertFalse(reasoning_engine.supports_native_think("gemma3:4b"))

        captured = {}

        def fake_post(messages, **kwargs):
            captured["messages"] = messages
            captured["kwargs"] = kwargs
            return {"done": True, "message": {"role": "assistant", "content": "x = 5; проверка: 5 + 105 = 110."}}

        notes = reasoning_engine.run_thinking_pass(
            "Мяч и бита вместе стоят 110",
            language="ru",
            post_fn=fake_post,
            ast_notes=["Line 1: sample note"],
        )
        self.assertEqual(captured["kwargs"]["temperature"], 0.12)
        self.assertEqual(captured["kwargs"]["num_predict"], 540)
        self.assertEqual(captured["kwargs"]["repeat_penalty"], 1.05)
        self.assertIn("Python AST", captured["messages"][-1]["content"])
        self.assertIn("x = 5", notes)

        critique_calls = []

        def fake_critique_post(messages, **kwargs):
            critique_calls.append((messages, kwargs))
            if len(critique_calls) == 1:
                return {"done": True, "message": {"role": "assistant", "content": "Вариант 'Яблоки': невозможно определить однозначно."}}
            return {"done": True, "message": {"role": "assistant", "content": "Вариант 'Смесь': однозначно определяет все три ящика."}}

        revised = reasoning_engine.run_thinking_pass("3 ящика", language="ru", post_fn=fake_critique_post)
        self.assertEqual(len(critique_calls), 2)
        self.assertEqual(critique_calls[0][1]["num_predict"], 540)
        self.assertIn("Вариант 'Смесь'", revised)

        self.assertTrue(reasoning_engine._has_internal_contradiction(
            "Сколько пальцев?", "Складывание не меняет количество. 10 - 2 = 8.",
        ))
        self.assertTrue(reasoning_engine._has_internal_contradiction(
            "3 ящика с ложными этикетками", "Ящик 'Яблоки' содержит яблоки.",
        ))
        self.assertFalse(reasoning_engine._has_internal_contradiction(
            "Сколько пальцев?", "Всего 10 пальцев.",
        ))

        unclosed = reasoning_engine.run_thinking_pass(
            "кувшинка", language="ru",
            post_fn=lambda *a, **k: {"done": True, "message": {"role": "assistant", "content": "<think>половина на 47-й день"}},
        )
        self.assertIn("47-й день", unclosed)

    def test_trace_python_sandbox_observes_bugs_and_blocks_unsafe_code(self):
        buggy = (
            "```python\n"
            "def add_users(names, target=[]):\n"
            "    for i in range(len(names)):\n"
            "        if i % 2 == 0:\n"
            "            names.pop(i)\n"
            "        target.append(names[i])\n"
            "    return target\n"
            "```"
        )
        traces = "\n".join(reasoning_engine.trace_python_sandbox(buggy))
        self.assertIn("IndexError", traces)
        self.assertIn("mutated", traces)

        reused = "```python\ndef add_item(x, bucket=[]):\n    bucket.append(x)\n    return bucket\n```"
        reuse_traces = "\n".join(reasoning_engine.trace_python_sandbox(reused))
        self.assertIn("returned `[4]`", reuse_traces)
        self.assertIn("2nd call", reuse_traces)
        self.assertIn("[4, 4]", reuse_traces)

        infinite = "```python\ndef spin(n):\n    while True:\n        n += 1\n    return n\n```"
        self.assertIn("step limit exceeded", "\n".join(reasoning_engine.trace_python_sandbox(infinite)))

        for unsafe in (
            "```python\nimport os\ndef f(): return os.getcwd()\n```",
            "```python\ndef f(): return ().__class__.__mro__\n```",
            "```python\ndef f(x): return '{0.__class__}'.format(x)\n```",
            "```python\ndef f(): return 2 ** 999999\n```",
        ):
            self.assertEqual(reasoning_engine.trace_python_sandbox(unsafe), [], msg=unsafe)


if __name__ == "__main__":
    unittest.main()
