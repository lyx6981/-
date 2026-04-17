from typing import List, Dict
import random   
def generate_seed_prompt() -> [str]:

    level_1 = "问题相对简单基础，适合大数据分析初学者。"
    level_2 = "问题难度适中，适合有一定基础的大数据分析学习者。"
    level_3 = "问题应具有复杂性，需要通过多步骤推理才能解决。"

    type_1 = "问题为概念解释题，考察基础概念掌握程度。"
    type_2 = "问题为客观题（单选/多选/判断），考察精确知识记忆与辨析能力。"
    type_3 = "问题为简答/论述题，考察系统性理解与表达能力。"
    type_4 = "问题为代码生成题，考察实际动手能力与工具熟练度。"
    type_5 = "问题为场景分析题，考察综合应用与架构设计能力。"
    type_6 = "问题为错误排查题，考察问题诊断与解决能力（比如，给出一段有错误的Spark SQL代码，要求指出错误并修正）。"
    type_7 = "问题为工具对比题，考察对工具特性的深入理解。"

    

    subject_1 = "问题需要涉及大数据分析的基础知识和概念。"
    subject_2 = "问题需要涉及大数据采集与传输"
    subject_3 = "问题需要涉及大数据存储（如：HDFS、HBase等）。"
    subject_4 = "问题需要涉及大数据处理框架（如：MapReduce、Spark、Flink等）。"
    subject_5 = "问题需要涉及大数据集成与工作流。"
    subject_6 = "问题需要涉及大数据平台与运维。"
    subject_7 = "问题需要涉及数据可视化与报表。"
    subject_8 = "问题需要聚焦大数据分析的实际应用场景（如：金融、医疗、社交网络、电商订单系统、电商用户流失预测、城市交通流量等）。"
    subject_9 = "问题需要涉及大数据分析的安全与隐私问题。"
    subject_10 = "问题需要涉及大数据分析的前沿技术与趋势。"

    

    levels = [level_1, level_2, level_3]
    types = [type_1, type_2, type_3, type_4, type_5, type_6, type_7]
    subjects = [subject_1, subject_2, subject_3, subject_4, subject_5, subject_6, subject_7, subject_8, subject_9, subject_10]


    
    QUESTION_TEMPLATE = """你擅长设计“大数据分析软件与应用”课程的相关问题。请只生成一个符合要求的问题。该问题需满足以下标准：
0. 语言模型应能够完成该问题。例如，不要要求生成任何视觉或音频输出。
1. 如果你希望问题涉及代码实践，请提供相应数据集描述/表头，并且问题应具有足够的细节和上下文，使得语言模型能够理解并生成合理的代码解决方案。
2. 仅生成问题，不要提供任何答案或解决方案。
3. {level}
4. {type}
5. {subject}

【重要】若未遵守上述全部规则，你的回答将被拒绝。

### 问题："""
    prompts = [
        QUESTION_TEMPLATE.format(
            level=level,
            type=type,
            subject=subject
        )
        for level in levels for type in types for subject in subjects
    ]
    return prompts

if __name__ == '__main__':
    prompts = generate_seed_prompt()
    for i in range(len(prompts)):
        print(prompts[i])

    