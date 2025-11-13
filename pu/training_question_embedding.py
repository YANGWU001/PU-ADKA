import torch
from transformers import AutoTokenizer, AutoModel
import json
from tqdm import tqdm
import numpy as np
import pickle
import os
# os.environ["TOKENIZERS_PARALLELISM"] = "false"


def embed_texts_batched(texts, batch_size=100):
    all_embeddings = {}
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i + batch_size]
        tokens = tokenizer(batch, return_tensors="pt", truncation=True, padding='longest', max_length=512)
        tokens = {k: v.cuda() for k, v in tokens.items()}
        with torch.no_grad():
            outputs = model(**tokens)
        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
        embeddings = np.array(embeddings)
        for tx, emb in zip(batch, embeddings):
            all_embeddings[tx] = emb
    return all_embeddings


def load_and_process(file_name):
    with open(file_name, "r") as f:
        data = json.load(f)
    
    questions = [case["question"] for case in data]

    # author_embeddings = {}
    # for case in tqdm(questions):
    #     author_name = case["author_name"]  
    #     documents = case["document"]      

      
    question_embeddings = embed_texts_batched(questions)
        

    return question_embeddings

if __name__ == "__main__":

    
    MODEL_PATH = "meta-llama/Llama-2-7b-hf" 
    INSTRUCTION_PATH = "../data/train.json"  
    SAVE_EMBEDDING_PATH = "../data/training_question_embeddings.pkl" 

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        device_map="auto",
    )
    # model = model.to('cuda')
    model.eval()

    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    model.resize_token_embeddings(len(tokenizer))


    print("START PROCESSING DATA...")
    author_embeddings = load_and_process(INSTRUCTION_PATH)


    with open(SAVE_EMBEDDING_PATH, "wb") as f:
        pickle.dump(author_embeddings, f)
    print(f"Embeddings saved to {SAVE_EMBEDDING_PATH}")
