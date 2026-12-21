"""Zero-shot prompts v1 (research.md R6). The answer format is enforced by the prompt (ADR-020)."""

from medbench.data import (
    LABELS,
    DaNetExample,
    Example,
    NLIExample,
    TaskName,
    TestExample,
)

SYSTEM = "Ты — опытный врач-эксперт. Отвечай точно и строго в указанном формате."

FORMAT_LINE = {
    TaskName.NLI: "Ответ: entailment | contradiction | neutral",
    TaskName.DANET: "Ответ: да | нет",
    TaskName.TEST: "Ответ: 1 | 2 | 3 | 4",
}


def _user_nli(e: NLIExample) -> str:
    return (
        "Определи логическое отношение между посылкой (фрагмент медицинской карты) и гипотезой.\n"
        "- entailment — гипотеза следует из посылки;\n"
        "- contradiction — гипотеза противоречит посылке;\n"
        "- neutral — гипотеза может быть как верной, так и неверной.\n\n"
        f"Посылка: {e.premise}\n"
        f"Гипотеза: {e.hypothesis}\n\n"
        "Последняя строка ответа должна иметь вид «Ответ: <метка>», где метка — entailment, "
        "contradiction или neutral."
    )


def _user_danet(e: DaNetExample) -> str:
    return (
        "Прочитай медицинский текст и ответь на вопрос «да» или «нет», опираясь на текст.\n\n"
        f"Текст: {e.context}\n"
        f"Вопрос: {e.question}\n\n"
        "Последняя строка ответа должна иметь вид «Ответ: да» или «Ответ: нет»."
    )


def _user_test(e: TestExample) -> str:
    options = "\n".join(f"{i}. {opt}" for i, opt in enumerate(e.options, start=1))
    return (
        "Это вопрос теста по общей врачебной практике. Ровно один вариант ответа верный.\n\n"
        f"Вопрос: {e.question}\n{options}\n\n"
        "Последняя строка ответа должна иметь вид «Ответ: <номер>», где номер — 1, 2, 3 или 4."
    )


def build_messages(task, e):
    if task == "RuMedNLI":
        system = (
            "Ты — медицинский эксперт. Определи логическую связь между двумя предложениями.\n"
            "Ответь ровно одним словом из списка: entailment, neutral, contradiction.\n"
            "entailment — второе предл  ожение логически следует из первого.\n"
            "contradiction — второе предложение противоречит первому.\n"
            "neutral — на основе первого предложения нельзя сделать однозначный вывод о втором."
        )
        user = f"Предложение 1: {e.premise}\nПредложение 2: {e.hypothesis}\nОтвет:"
    elif task == "RuMedDaNet":
        system = (
            "Ты — медицинский ассистент. Ответь на вопрос, опираясь только на контекст. "
            "Ответ должен быть одним словом: «да» или «нет»."
        )
        user = (
            "Прочитай медицинский текст и ответь на вопрос «да» или «нет», опираясь на текст.\n\n"
            f"Текст: {e.context}\nВопрос: {e.question}\n\nПоследняя строка ответа должна иметь вид «Ответ: да» или «Ответ: нет»."
        )
    else:
        options = "\n".join(f"{i}. {v}" for i, v in enumerate(e.options, 1))
        system = (
            "Ты — опытный врач-эксперт. Отвечай точно и строго в указанном формате."
        )
        user = (
            "Это вопрос теста по общей врачебной практике. Ровно один вариант ответа верный.\n\n"
            f"Вопрос: {e.question}\n{options}\n\nПоследняя строка ответа должна иметь вид «Ответ: <номер>», где номер — 1, 2, 3 или 4."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def correction(task):
    return {
        "role": "user",
        "content": "Ответь одной строкой: Ответ: "
        + " | ".join(map(str, LABELS[task]))
        + " (выбери одно значение).",
    }


def parse(task, raw):
    import re

    # Ignore enclosed thinking, parse last nonempty answer only.
    raw = re.sub(
        r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE
    ).strip()
    if not raw:
        return None
    line = raw.splitlines()[-1].strip().replace("**", "").strip()
    line = (
        re.sub(r"^Ответ\s*:\s*", "", line, flags=re.IGNORECASE).strip(" .«»`").lower()
    )
    return next((x for x in LABELS[task] if str(x) == line), None)


def correction_message(task: TaskName | str) -> dict[str, str]:
    return {
        "role": "user",
        "content": "Не удалось распознать ответ. Ответь заново одной строкой строго в формате "
        f"«{FORMAT_LINE[TaskName(task)]}» (выбери одно значение).",
    }
