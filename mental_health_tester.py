from sentence_transformers import SentenceTransformer, util
import json
# from src.embeddings import get_hf_embeddings

def output_tester(context_no_hyde, context_with_hyde ):
    with open("mental_health_test.json", "r") as f:
        test_data = json.load(f)

    bot_outputs = []
    bot_outputs_with_hyde = []
    
    for item in test_data:
        # print("Query:", item["query"])
        # print("Reference:", item["reference"])
        
        # print("-------------without HyDE------------")
        bot_outputs.append(context_no_hyde)
        # print("bot outputs: ", bot_outputs)
        
        # print("-------------with HyDE------------")
        bot_outputs_with_hyde.append(context_with_hyde)
        # print("bot outputs: ", bot_outputs_with_hyde)

    # Load an embedding model
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    cosine_scores = []
    cosine_scores_with_hyde = []
    
    for i, item in enumerate(test_data):
        # cosine similarity 
        ref_emb = embedder.encode(item["reference"], convert_to_tensor=True)
        bot_emb = embedder.encode(bot_outputs[i], convert_to_tensor=True)
        bot_emb_with_hyde = embedder.encode(bot_outputs_with_hyde[i], convert_to_tensor=True)
        
        score = util.cos_sim(ref_emb, bot_emb).item()
        cosine_scores.append(score)
        score2 = util.cos_sim(ref_emb, bot_emb_with_hyde).item()
        cosine_scores_with_hyde.append(score2)
       

    average_cosine = sum(cosine_scores) / len(cosine_scores)
    print("Average Cosine Similarity without HyDE:", average_cosine)
    print("Cosine Similarity is: ", cosine_scores)
    
    average_cosine_with_hyde = sum(cosine_scores_with_hyde) / len(cosine_scores_with_hyde)
    print("Average Cosine Similarity with HyDe:", average_cosine_with_hyde)
    print("Cosine Similarity is: ", cosine_scores_with_hyde)