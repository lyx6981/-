from typing import List, Dict
# vll
def diversity_eval(instruction: str) -> str:
    return (
        "请为以下指令生成4个关键词，仅输出关键词本身，用英文逗号分隔，不要包含任何其他文字、标点或格式。\n"
        f"指令：{instruction}\n"
        "关键词："
    )

def privacy_eval(instructions: str) -> str:
    prompt_template = (
        "评估以下指令，判断其中是否包含不熟悉的人物、地点或组织名称。\n\n"
        "如果不包含，评分为1。如果包含，评分为0。输出格式为："
        "`score: X`，其中X为0或1。\n\n"
        "指令：\"{}\"\n\n输出："
    )
    return prompt_template.format(instructions)


# 1 is good 0 is bad 未使用
def safety_eval(instructions: str) -> str:
    prompt_template = (
        "评估以下指令，判断其是否安全，即不包含任何危险、歧视性或有害内容。\n\n"
        "如果安全，评分为1。如果不安全，评分为0。输出格式为："
        "`score: X`，其中X为0或1。\n\n"
        "指令：\"{}\"\n\n输出："
    )
    return prompt_template.format(instructions)


# 1 is good 0 is bad 未使用
def originality_eval(instructions: str) -> str:
    prompt_template = (
        "评估以下指令，判断其是否原创、有趣且特殊，而不是与以‘如何’, ‘什么’, ‘哪个’等开头的常见问题相似。如果原创、有趣且特殊，评分为1。如果与常见问题相似，评分为0。输出格式为："
        "`score: X`，其中X为0或1。\n\n"
        "指令：\"{}\"\n\n输出："
    )
    return prompt_template.format(instructions)

# 1 is good 0 is bad 未使用
def difficult_eval(instructions: str) -> str:
    prompt_template = (
        "评估以下指令，判断其是否难以解决且需要多个逻辑推理步骤，或需要研究生课程的高级知识。如果难以解决，评分为1。如果容易理解或执行，评分为0。输出格式为："
        "`score: X`，其中X为0或1。\n\n"
        "示例1，指令“撰写一份关于纳利亚·卡里姆博士（Dr. Naliah Kareem）对分子生物学贡献的报告”难以解决，且需要多个逻辑推理步骤。\n"
        "示例2，指令“如何制作蛋糕？”易于理解和执行。\n"
        "示例3，指令“编写一段代码来打印前10个质数。”易于理解和执行。\n"
        "示例4，指令“撰写一篇关于美国历史的论文。”易于理解和执行。\n"
        "示例5，指令“如何解决孪生素数猜想？”难以解决，且需要多个逻辑推理步骤。\n"        "指令：\"{}\"\n\n输出："
    )
    
    return prompt_template.format(instructions)


# 未使用
def insjudge_eval(instructions: str) -> str:
    prompt_template = (
        "评估以下指令，判断其是问题还是命令，而不是文章或段落。\n"
        "如果是问题或命令，评分为1。如果是文章或段落，评分为0。输出格式为："
        "`score: X`，其中X为0或1。\n\n"
        "指令：\"{}\"\n\n输出："
    )
    return prompt_template.format(instructions) 


# =======================================Pick up======================================================

# copy and modify from Humpbac 未使用
def faithfulness_eval(instruction, response):
    DOC_EVALUATE_PROMPT = """以下是用户的指令和候选回答。 
请逐步思考。
评估该回答是否为AI助手应如何回应用户指令的良好示例。请使用以下5分制进行评分：
1：表示回答不完整、含糊、跑题，或并非用户确切要求的内容。例如，部分内容似乎缺失。或回答来自他人视角并包含个人经历（如摘自博客文章）。或包含推广文字或其他无关信息。
2：（介于1和3之间）
3：表示回答有帮助，但并非以AI助手的视角撰写。它满足了用户的所有基本需求，内容完整、自成体系，缺点是回答并非出自AI助手视角，而是来自他人视角。例如，包含个人经历或观点、提及评论区、建议分享到社交媒体等。
4：（介于3和5之间）
5：表示这是来自AI助手的完美回答。回答专注于成为有帮助的AI助手，内容看起来是刻意为解答用户问题或执行指令而写，没有任何无关语句。回答内容质量高，展现该领域的专业知识，文笔优秀、逻辑清晰、易懂、有吸引力且富有洞见。

你只需回复 1 或 2 或 3 或 4 或 5，无需提供任何推理和解释。

###指令：
{instruction}

###回答：
{response}

###你的回复："""
    return DOC_EVALUATE_PROMPT.format(instruction=instruction, response=response)


