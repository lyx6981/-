def q2a(question):
    '''
    x -> y
    alpaca prompt
    '''
    # ANSWER_TEMPLATE = """You're a intelligent assitant. Below is an instruction that describes a task. Write a response that appropriately completes the request. If you are not sure about the task answers, just response: "I don't know." ### Instruction: {question}. ### Response:"""
    ANSWER_TEMPLATE ="""你是一个乐于助人、尊重他人且诚实可靠的助手。请始终尽可能提供有益的帮助，同时保证内容安全。如果你不知道某个问题的答案，请不要分享虚假信息。你的回答需要满足以下要求：
1、正确
2、信息完整
3、与问题相关
4、表达清晰
5、严格遵循指令
6、不是越长越好，而是适当的长度。

### 指令：
{question}

### 回复："""
    return ANSWER_TEMPLATE.format(question=question)
