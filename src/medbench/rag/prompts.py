from medbench.eval.predictions import LABELS


def build_messages(task, e):
    if task == "RuMedNLI":
        system = (
            "Ты — медицинский эксперт. Определи логическую связь между двумя предложениями.\n"
            "Ответь ровно одним словом из списка: entailment, neutral, contradiction.\n"
            "entailment — второе предложение логически следует из первого.\n"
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
        + " | ".join(sorted(map(str, LABELS[task])))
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
