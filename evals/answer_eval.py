import asyncio
import json
from pathlib import Path

from anthropic import AsyncAnthropic
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from app.config import settings
from app.main import app, lifespan # rag , agent inside it without make the service

EVAL_SET = Path(__file__).parent / "eval_set.json" 


def said_not_found(answer):
    answer = answer.lower()
    return any(w in answer for w in ["don't have this information", "could not find", "couldn't find"]) #rag -> return don't have this information | agent -> return could not find


async def ask(question):
    context = await app.state.rag.retrieve(question)
    if not context:
        return "I don't have this information", []
    answer = await app.state.rag.llm.answer(question, context)
    return answer, [c["text"] for c in context] # return the answer and the text of chunk 

async def agent(question):
    result = await app.state.agent.ask(question) # return answer, source, queries
    chunks = []
    for query in result["queries"]:
        for c in await app.state.rag.retrieve(query): # search again to return chunk
            chunks.append(c["text"])
    return result["answer"], chunks  


async def evaluate(name, get_answer, eval_set, faithfulness):
    scores = []
    refused = 0
    failed = 0  # answers the judge could not grade
    for item in eval_set:
        answer, chunks = await get_answer(item["question"]) # get answer from claude

        if item["page"] is None:  # question has no answer in the documents
            if said_not_found(answer):
                refused += 1  # Claude refused correctly
            else:
                print(f"  [{name}] answered a question with no answer: {item['question'][:50]} -> {answer[:100]!r}")
        elif not said_not_found(answer):  # question has an answer, and Claude answered
            try:
                result = await faithfulness.ascore(
                    user_input=item["question"], response=answer, retrieved_contexts=chunks
                )
                scores.append(result.value) # add score for faithfulness
                if result.value < 0.8:  # show weak answers to see what Claude added
                    print(f"  [{name}] low {result.value:.2f}: {item['question'][:60]}")
                    print(f"    answer: {answer[:200]}")
            except Exception as e:  # one failed grade should not stop the whole eval
                failed += 1
                print(f"  [{name}] judge failed on: {item['question'][:50]} ({type(e).__name__})")

    # after all questions: print the totals once
    unanswerable = sum(1 for item in eval_set if item["page"] is None)   # = 5
    faith = sum(scores) / len(scores) if scores else 0.0
    print(f"/{name}   Faithfulness: {faith:.2f} (on {len(scores)} answers, {failed} failed)   Refused correctly: {refused}/{unanswerable}")


async def main():
    eval_set = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    # 10 questions with an answer + the 5 without one (indices 20-24) -> cheaper runs
    eval_set = eval_set[:10] + eval_set[20:]
    # eval_set = eval_set[:3]   # quick check that the script runs to the end

    # the judge only grades the answers, so it can be a different model than the project
    # max_tokens: room for the judge's JSON verdicts on long answers (it is a limit, not a cost)
    judge = llm_factory("claude-haiku-5-5", provider="anthropic",
     client=AsyncAnthropic(api_key=settings.anthropic_api_key), max_tokens=8192)
    faithfulness = Faithfulness(llm=judge)

    async with lifespan(app):
        await evaluate("ask", ask, eval_set, faithfulness)
        # the agent is the most expensive part (several steps per question)
        await evaluate("agent", agent, eval_set, faithfulness)


if __name__ == "__main__":
    asyncio.run(main())