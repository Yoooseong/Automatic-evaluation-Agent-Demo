import json
from pathlib import Path

SEED_FILE = Path(__file__).with_name('golden_dataset.json')
MD_FILE = Path(__file__).with_name('golden_dataset.md')

QUESTION_TEMPLATES = [
    '公司关于{}的最新规定是什么？',
    '如何申请{}？',
    '{}是否有报销政策？',
    '{}的流程是怎样的？',
    '如果我想咨询{}，该怎么做？',
    '请说明{}的处理规范。',
    '{}的审批要求有哪些？',
    '{}需要哪些材料？',
]

ITEMS = [
    {
        'topic': '迟到扣款',
        'answer': '迟到30分钟以内扣款50元，超过30分钟按旷工半天处理。',
    },
    {
        'topic': '年假',
        'answer': '需提前3天在OA系统提交申请，经部门经理审批。',
    },
    {
        'topic': '差旅报销',
        'answer': '差旅报销需提交差旅申请单、出差审批、发票原件和交通票据。',
    },
    {
        'topic': '加班审批',
        'answer': '加班需提前填写申请，主管审批后方可计入加班时长。',
    },
    {
        'topic': '病假流程',
        'answer': '病假需提供医疗证明，并在OA请假系统提交流程。',
    },
    {
        'topic': '出差标准',
        'answer': '出差标准按城市级别区分，交通和住宿费用按规定报销。',
    },
    {
        'topic': '年终奖金',
        'answer': '年终奖金根据绩效评定和公司利润情况发放。',
    },
    {
        'topic': '办公用品采购',
        'answer': '办公用品采购需填写申请单并由部门经理审批。',
    },
    {
        'topic': '员工转正',
        'answer': '试用期满需提交转正申请，经部门经理和HR审核。',
    },
    {
        'topic': '档案管理',
        'answer': '员工档案由HR负责保存和更新，重要资料不得外传。',
    },
]


def build_records(seed_file: Path, md_file: Path, total: int = 500):
    with seed_file.open('r', encoding='utf-8') as f:
        seeds = json.load(f)

    records = []
    for item in seeds:
        records.append(item)

    current_id = max(item['id'] for item in records) + 1
    doc_base = 3000

    while len(records) < total:
        template = QUESTION_TEMPLATES[len(records) % len(QUESTION_TEMPLATES)]
        item = ITEMS[len(records) % len(ITEMS)]
        question = template.format(item['topic'])
        record = {
            'id': current_id,
            'question': question,
            'standard_answer': item['answer'],
            'gold_doc_ids': [f'doc_{doc_base + current_id}'],
        }
        records.append(record)
        current_id += 1

    with md_file.open('w', encoding='utf-8') as md:
        md.write('# Golden Dataset for LLM-as-Judge Pipeline\n')
        md.write('\n')
        for rec in records:
            md.write(f'## {rec["id"]}\n')
            md.write(f'- Question: {rec["question"]}\n')
            md.write(f'- Standard Answer: {rec["standard_answer"]}\n')
            md.write(f'- Gold Doc IDs: {", ".join(rec["gold_doc_ids"])}\n')
            md.write('\n')

    print(f'已生成 {len(records)} 条测试集到 {md_file}')


if __name__ == '__main__':
    build_records(SEED_FILE, MD_FILE, total=500)
