"""Build a dual-Piper demonstration plan in the operator's category order."""

import random


def make_prompt_plan(experiment, categories, seed=None):
    if not categories:
        raise ValueError("至少需要一种 prompt")
    names, tasks, rows = set(), set(), []
    clean = []
    for item in categories:
        name, task, count = item["name"].strip(), item["task"].strip(), item["count"]
        if not name or not task or any(c in name + task for c in "\r\n\x00"):
            raise ValueError("类别和 prompt 必须是非空单行文本")
        if name in names or task in tasks:
            raise ValueError("类别名称和 prompt 内容不能重复，请合并重复场景的数量")
        if type(count) is not int or count < 1:
            raise ValueError("每类数量必须为正整数")
        names.add(name)
        tasks.add(task)
        clean.append({"name": name, "task": task, "count": count})
        rows.extend(
            {"prompt_category": name, "display": f"{name}（目标 {count} 回合）", "task": task}
            for _ in range(count)
        )
    if seed is None:
        seed = random.SystemRandom().randrange(2**32)
    return {
        "format": "piper_task_plan_v1",
        "experiment": experiment,
        "prompt_mode": "quota_grouped",
        "seed": seed,
        "prompt_categories": clean,
        "episodes": [dict(row, episode=i) for i, row in enumerate(rows, 1)],
    }


def input_prompt_plan(experiment, seed=None):
    def text(message):
        while True:
            value = input(message).strip()
            if value.lower() == "q":
                raise KeyboardInterrupt
            if value and not any(c in value for c in "\r\n\x00"):
                return value
            print("请输入非空单行文本。", flush=True)

    def number(message):
        while True:
            value = text(message)
            try:
                count = int(value)
                if count > 0:
                    return count
            except ValueError:
                pass
            print("请输入大于 0 的整数。", flush=True)

    print("【设置 Prompt 配额】依次输入类别、内容和保留条数；q 或 Ctrl+C 取消。", flush=True)
    count = number("Prompt 一共有几种：")
    categories = []
    for i in range(count):
        while True:
            name = text(f"第 {i + 1}/{count} 类名称：")
            if name not in {c["name"] for c in categories}:
                break
            print("类别名称重复，请重新输入。", flush=True)
        while True:
            task = text("该类 Prompt 内容（训练用任务描述）：")
            if task not in {c["task"] for c in categories}:
                break
            print("Prompt 内容重复，请合并配额或输入不同场景。", flush=True)
        amount = number("该类需要保留多少个 episode：")
        categories.append({"name": name, "task": task, "count": amount})
    plan = make_prompt_plan(experiment, categories, seed)
    print(f"共 {len(plan['episodes'])} 回合，按类别输入顺序采集：", flush=True)
    for item in plan["prompt_categories"]:
        print(f"  {item['name']}：{item['count']} 条\n  Prompt: {item['task']}", flush=True)
    while True:
        answer = input("确认以上配额，输入 CONFIRM 继续；q 取消后重新设置：").strip()
        if answer == "CONFIRM":
            return plan
        if answer.lower() == "q":
            raise KeyboardInterrupt
        print("请输入 CONFIRM 或 q。", flush=True)
