from datasets import Dataset
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas import evaluate
from initials.load_data import prepare_knowledge_base
from src.rag_chain import MentalHealthAI
from src.llms import get_llm


def ragas_evaluation():
    data = {"user_input": [], "contexts": [], "ground_truth": [], "response": []}
    question = [
        "I feel completely overwhelmed with school and personal issues.",
        "I’ve been feeling really lonely lately.",
        "I keep thinking I’m not good enough.",
        "I can’t stop overthinking everything.",
        "I feel so angry and frustrated.",
    ]
    truths = [
        "It’s completely okay to feel this way — when life pulls you in multiple directions, it’s natural to feel overloaded. That overwhelm often comes when your brain is trying to juggle too much at once without enough space to recover. Psychologically, this can activate your stress response system, leaving you mentally and emotionally drained (Source [1]). One small step that can help is to do a “brain dump” — write down everything on your mind without editing it. This helps create distance between you and your thoughts, making them more manageable. Then, try identifying just one small thing you can do today — even something simple like drinking water or replying to one message. You don’t have to fix everything at once — just start with one thing.",
        "That’s a meaningful and difficult feeling to sit with — thank you for sharing it. Loneliness can feel like invisibility, even when you're surrounded by others. It affects both emotional and physical well-being, and research shows it's as impactful on health as smoking 15 cigarettes a day (Source [2]). But the good news is that small steps can start to rebuild connection. If you’re not ready to talk to someone about how you’re feeling, even light social contact — like saying hello to someone or joining an online group you’re curious about — can create little threads of connection. What’s one small way you could reach out today, even just digitally?",
        "It’s painful to carry that feeling — but you’re not alone in it. That inner critic often comes from early experiences or unrealistic expectations, not from who you truly are. Psychologists call this “negative core beliefs,” and they can quietly influence how you see yourself (Source [3]). One small practice that can help is to catch that thought and ask: “Is this absolutely true? What would I say to a friend who felt this way?” Treating yourself with the same kindness you’d offer someone else can slowly shift how you speak to yourself. You're not failing — you're being human.",
        "Overthinking can feel like your brain won’t give you a break — and it’s exhausting. It often comes from a need for control or fear of making the wrong choice, which can lead to decision paralysis and anxiety (Source [4]). One helpful technique is to create a “worry window” — set a timer for 10–15 minutes where you allow yourself to think about everything on your mind. When the timer ends, gently redirect yourself to something grounding, like a walk or a task. It’s not about stopping thoughts entirely, but about learning when and how to engage with them. Ask yourself: 'Is this helping me solve something, or is it just keeping me stuck?'",
        "Anger and frustration are valid emotions — they usually show up when something feels unfair, blocked, or deeply important to you. Instead of judging yourself for feeling this way, try to get curious about what the anger is protecting or pointing to underneath (Source [5]). Is it exhaustion? Hurt? A need that’s gone unmet for too long? One small thing that can help is giving your body a physical release — like a brisk walk, squeezing a stress ball, or journaling uncensored thoughts. Then, ask: “What’s one small need I can meet for myself right now?” That turns anger into insight.",
    ]

    bot = MentalHealthAI(prepare_knowledge_base())

    for i, q in enumerate(question):
        context, response = bot.ask(q)

        # appending to the dataset
        data["user_input"].append(q)
        data["contexts"].append([context])  # pitfall: list of context
        data["response"].append(response)
        data["ground_truth"].append(truths[i])

    dataset = Dataset.from_dict(data)

    results = evaluate(
        dataset=dataset,
        metrics=[context_recall, context_precision, faithfulness, answer_relevancy],
        llm=get_llm(),
    )

    # metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
    print("RAGAs evaluation results")
    print("results: ", results)
    return results


# func call
ragas_evaluation()
