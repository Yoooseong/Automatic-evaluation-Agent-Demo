import json
import os
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    from zai import ZhipuAiClient
except ImportError as exc:
    ZhipuAiClient = None
    IMPORT_ERROR = exc

try:
    from rag_index import RagIndexer
except Exception:
    RagIndexer = None

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / '.env'
MD_PATH = BASE_DIR / 'golden_dataset.md'
JSON_PATH = BASE_DIR / 'golden_dataset.json'
RESULTS_PATH = BASE_DIR / 'evaluation_results.json'


@dataclass
class TestCase:
    id: int
    question: str
    standard_answer: str
    gold_doc_ids: List[str]


@dataclass
class CaseResult:
    test_case: TestCase
    model_answer: str
    judge_output: Dict[str, Any]


class EnvLoader:
    @staticmethod
    def load_api_key() -> str:
        if load_dotenv is not None and ENV_PATH.exists():
            load_dotenv(dotenv_path=ENV_PATH)
        api_key = os.getenv('ZHIPU_API_KEY')
        if not api_key:
            raise EnvironmentError(
                'ZHIPU_API_KEY not found in environment or .env file. Please set it in .env.'
            )
        return api_key


class GoldenDatasetLoader:
    def __init__(self, md_file: Path = MD_PATH, json_file: Path = JSON_PATH):
        self.md_file = md_file
        self.json_file = json_file

    def load(self) -> List[TestCase]:
        if self.md_file.exists():
            return self._load_from_md(self.md_file)
        if self.json_file.exists():
            return self._load_from_json(self.json_file)
        raise FileNotFoundError('golden_dataset.md or golden_dataset.json not found in AI/Agent_Item.')

    def _load_from_json(self, path: Path) -> List[TestCase]:
        with path.open('r', encoding='utf-8') as f:
            records = json.load(f)
        return [
            TestCase(
                id=record['id'],
                question=record['question'],
                standard_answer=record['standard_answer'],
                gold_doc_ids=record.get('gold_doc_ids', []),
            )
            for record in records
        ]

    def _load_from_md(self, path: Path) -> List[TestCase]:
        text = path.read_text(encoding='utf-8')
        blocks = re.split(r'^##\s*', text, flags=re.M)
        cases: List[TestCase] = []
        for block in blocks:
            block = block.strip()
            if not block or block.startswith('#'):
                continue
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            header = lines[0]
            case_id = int(header)
            question = self._extract_field(lines, 'Question')
            standard_answer = self._extract_field(lines, 'Standard Answer')
            gold_doc_ids = self._extract_field(lines, 'Gold Doc IDs')
            doc_ids = [doc.strip() for doc in gold_doc_ids.split(',')] if gold_doc_ids else []
            cases.append(TestCase(id=case_id, question=question, standard_answer=standard_answer, gold_doc_ids=doc_ids))
        return cases

    @staticmethod
    def _extract_field(lines: List[str], field_name: str) -> str:
        prefix = f'- {field_name}: '
        for line in lines:
            if line.startswith(prefix):
                return line[len(prefix) :].strip()
        return ''


class ZhipuClientProvider:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self._client = None

    def get_client(self):
        if ZhipuAiClient is None:
            raise ImportError(
                '无法导入 zai.ZhipuAiClient。请先安装依赖：pip install -r requirements.txt'
            ) from IMPORT_ERROR
        if self._client is None:
            self._client = ZhipuAiClient(api_key=self.api_key)
        return self._client


class StreamedZhipuRunner:
    def __init__(self, client_provider: ZhipuClientProvider):
        self.client = client_provider.get_client()

    def stream_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = 'glm-5.2',
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stream: bool = True,
    ) -> str:
        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            stream=stream,
        )
        full_text = ''
        for chunk in response:
            if not getattr(chunk, 'choices', None):
                continue
            choice = chunk.choices[0]
            delta = getattr(choice, 'delta', None)
            if delta is None:
                continue
            if hasattr(delta, 'content') and delta.content:
                text = delta.content
                full_text += text
                print(text, end='', flush=True)
            if getattr(choice, 'finish_reason', None):
                break
        print('\n')
        return full_text


class LLMEvaluator:
    @staticmethod
    def build_generation_prompt(test_case: TestCase) -> str:
        doc_text = ', '.join(test_case.gold_doc_ids) if test_case.gold_doc_ids else '无'
        return (
            '你是企业内部智能助手。请根据以下问题给出简明准确的回答，避免输出无关信息。'
            f'\n问题：{test_case.question}'
            f'\n参考文档ID：{doc_text}'
            '\n请结合公司规则和流程给出标准答案风格的回答。'
        )

    @staticmethod
    def build_judge_prompt(test_case: TestCase, model_answer: str) -> str:
        return (
            '你是一位专业评测官，负责判断模型回答与标准答案的匹配度。'
            '请根据事实准确性、完整性、表达清晰度、是否存在误导或不符合标准答案的内容进行评分。'
            '\n请输出一个合法JSON对象，字段必须包括 score、verdict、reason、summary。'
            '\n评分规则：0-100，90-100为完全一致，70-89为基本满足，低于70为不合格。'
            f'\n问题：{test_case.question}'
            f'\n模型回答：{model_answer}'
            f'\n标准答案：{test_case.standard_answer}'
            '\n请在 summary 中说明主要差异，verdict 只能是 合格 或 不合格。'
        )

    def judge(self, runner: StreamedZhipuRunner, test_case: TestCase, model_answer: str) -> Dict[str, Any]:
        print('--- 评估中 ---')
        prompt = self.build_judge_prompt(test_case, model_answer)
        raw = runner.stream_completion(messages=[{'role': 'user', 'content': prompt}])
        cleaned = raw.strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # 尝试从最后一个花括号提取 JSON
            match = re.search(r'\{.*\}$', cleaned, flags=re.S)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
            return {'score': 0, 'verdict': '不合格', 'reason': '评估结果不是有效 JSON', 'summary': cleaned}


class EvaluationPipeline:
    def __init__(self, runner: StreamedZhipuRunner, dataset: List[TestCase]):
        self.runner = runner
        self.dataset = dataset
        self.evaluator = LLMEvaluator()

    def run(self, limit: Optional[int] = None) -> List[CaseResult]:
        cases = self.dataset if limit is None else self.dataset[:limit]
        results: List[CaseResult] = []
        for index, case in enumerate(cases, 1):
            print(f'\n=== 测试用例 {index}/{len(cases)} | ID={case.id} ===')
            generation_prompt = self.evaluator.build_generation_prompt(case)
            print('\n-- 生成回答 --')
            answer = self.runner.stream_completion(messages=[{'role': 'user', 'content': generation_prompt}])
            print('-- 生成完成 --\n')
            judge_output = self.evaluator.judge(self.runner, case, answer)
            results.append(CaseResult(test_case=case, model_answer=answer, judge_output=judge_output))
            self._persist_partial(results)
        return results

    @staticmethod
    def _persist_partial(results: List[CaseResult]) -> None:
        payload = [
            {
                'id': result.test_case.id,
                'question': result.test_case.question,
                'standard_answer': result.test_case.standard_answer,
                'gold_doc_ids': result.test_case.gold_doc_ids,
                'model_answer': result.model_answer,
                'judge_output': result.judge_output,
            }
            for result in results
        ]
        with RESULTS_PATH.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def summarize(results: List[CaseResult]) -> Dict[str, Any]:
        scores = [min(max(int(result.judge_output.get('score', 0)), 0), 100) for result in results]
        pass_count = sum(1 for result in results if result.judge_output.get('verdict', '') == '合格')
        average = sum(scores) / len(scores) if scores else 0.0
        return {
            'total_cases': len(results),
            'average_score': round(average, 2),
            'pass_count': pass_count,
            'pass_rate': round(pass_count / len(results) * 100, 2) if results else 0.0,
            'min_score': min(scores) if scores else 0,
            'max_score': max(scores) if scores else 0,
        }


def main() -> int:
    api_key = EnvLoader.load_api_key()
    loader = GoldenDatasetLoader()
    dataset = loader.load()
    client_provider = ZhipuClientProvider(api_key=api_key)
    runner = StreamedZhipuRunner(client_provider)
    # initialize or load RAG index
    rag = None
    if RagIndexer is not None:
        try:
            rag = RagIndexer()
            # build if empty
            try:
                rag.build_from_md(MD_PATH)
            except Exception:
                pass
        except Exception:
            rag = None

    pipeline = EvaluationPipeline(runner, dataset)

    import argparse

    parser = argparse.ArgumentParser(description='LLM-as-Judge 自动化评估流水线')
    parser.add_argument('--limit', type=int, default=10, help='最多评估的测试用例数量')
    parser.add_argument('--all', action='store_true', help='评估全部测试用例')
    parser.add_argument('--no-save', action='store_true', help='不保存中间结果')
    args = parser.parse_args()

    limit = None if args.all else args.limit
    # if RAG available, integrate retrieval into prompt construction by wrapping evaluator methods
    if rag is not None:
        original_build_generation = pipeline.evaluator.build_generation_prompt

        def build_generation_with_retrieval(test_case: TestCase) -> str:
            retrieved = rag.retrieve(test_case.question, n=3)
            context = '\n'.join([r['content'] for r in retrieved]) if retrieved else ''
            base_prompt = original_build_generation(test_case)
            return base_prompt + '\n\n参考检索内容：\n' + context

        pipeline.evaluator.build_generation_prompt = build_generation_with_retrieval

        original_build_judge = pipeline.evaluator.build_judge_prompt

        def build_judge_with_context(test_case: TestCase, model_answer: str) -> str:
            retrieved = rag.retrieve(test_case.question, n=3)
            context = '\n'.join([r['content'] for r in retrieved]) if retrieved else ''
            return original_build_judge(test_case, model_answer) + '\n\n参考检索内容：\n' + context

        pipeline.evaluator.build_judge_prompt = build_judge_with_context

    results = pipeline.run(limit=limit)
    summary = pipeline.summarize(results)
    print('\n=== 评估统计 ===')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.no_save:
        RESULTS_PATH.write_text(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'已保存评估结果到 {RESULTS_PATH}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
