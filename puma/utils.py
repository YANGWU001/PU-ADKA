import json
import pickle
import hashlib
import os
import logging
import torch
import pandas as pd
import numpy as np
from .env import CustomEnv
import tqdm
from .agent import MultiAgentDQN, TwoTowerModel,AttentionMatchingModel
from openai import OpenAI
client = OpenAI(api_key="xxx")




logger = logging.getLogger(__name__)




def get_cache_key(context_qa_pairs):

    normalized_data = json.dumps(
        sorted(context_qa_pairs, key=lambda x: json.dumps(x, sort_keys=True)),
        ensure_ascii=False,
        sort_keys=True
    )
    return hashlib.md5(normalized_data.encode('utf-8')).hexdigest()

import torch

def get_model_outputs(attention_model, question_embedding, annotator_embedding):
    with torch.no_grad():
        
        question_emb = attention_model.input_projection(torch.tensor(question_embedding, dtype=torch.float32)).squeeze(0)
        annotator_emb = attention_model.input_projection(torch.tensor(annotator_embedding, dtype=torch.float32)).squeeze(0)

       
        print("question_emb shape:", question_emb.shape)
        print("annotator_emb shape:", annotator_emb.shape)

        
        x = torch.stack([question_emb, annotator_emb], dim=1)  # (1, 2, hidden_dim)

        
        x = attention_model.transformer_encoder(x)  # (1, 2, hidden_dim)

        
        question_out = x[:, 0, :]  # (1, hidden_dim)
        annotator_out = x[:, 1, :]  # (1, hidden_dim)

       
        combined_embedding = torch.cat([question_out, annotator_out], dim=-1)  # (1, hidden_dim * 2)

     
        last_hidden_layer = combined_embedding
        for i in range(len(attention_model.matching_layer) - 1):
            last_hidden_layer = attention_model.matching_layer[i](last_hidden_layer)

    
        final_score = attention_model.matching_layer[-1](last_hidden_layer)
        final_score = torch.sigmoid(final_score)

    return last_hidden_layer, final_score



def load_reward_cache(CACHE_FILE):
   
    if not os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "wb") as f: 
            pickle.dump({}, f,protocol=pickle.HIGHEST_PROTOCOL)
        return {}

    try:
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)
    except (EOFError, pickle.UnpicklingError):
        return {}

def append_reward_cache(CACHE_FILE,new_cache):
 
    # old_cache = load_reward_cache(CACHE_FILE)
    # old_cache.update(new_data)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(new_cache, f,protocol=pickle.HIGHEST_PROTOCOL)


def get_infer_prompt(context_qa_pairs,valid_set):
    system_message = (
        "You will be given multiple question-answer pairs as context. "
        "Use these examples to infer the answer pattern and provide an appropriate response. \n\n"
        "Context examples:\n"
    )

    context_examples = "\n\n".join(
        [f"Q: {q}\nA: {a}" for q, a in context_qa_pairs]
    )

    prompts = []
    for question in [case["question"] for case in valid_set]:
        prompt = f"{system_message}{context_examples}\n\nNow, answer the following question appropriately.\nQ: {question}\n, the output should be in format: A:<only generated answer>"
        mess = [{"role": "user", "content": prompt}]
        prompts.append(mess)
    return prompts

def get_infer_response(infer_llm,infer_sampling_params,prompts):
    results = []
    outputs = infer_llm.chat(messages=prompts, sampling_params=infer_sampling_params)
    for output in outputs:
        generated_text = output.outputs[0].text
        results.append(generated_text.strip())
    return results


def get_judge_response(judge_llm,judge_sampling_params,prompts):
    results = []
    outputs = judge_llm.chat(messages=prompts, sampling_params=judge_sampling_params)
    for output in outputs:
        generated_text = output.outputs[0].text
        results.append(generated_text.strip())
    return results



def get_judge_prompt(data,ga):
    questions = [i["question"] for i in data]
    sa = [i["answer"] for i in data]
    prompts = []

    judge_system_prompt = '''
    You are an AI assistant tasked with evaluating the semantic similarity between a "Standard Answer" and a "Generated Answer" for multiple question-answer pairs. Your evaluation criteria are: \n

    1. **Semantic Match**: \n
    - The Generated Answer should fully address the core information in the Standard Answer. \n
    - If the Generated Answer matches the meaning of the Standard Answer, assign a score of **1**. \n
    - If the Generated Answer does not match the Standard Answer or diverges significantly in meaning, assign a score of **0**. \n

    2. **Supplementary Information**: \n
    - If the Generated Answer includes extra details that do not conflict with the Standard Answer, consider it a match (**1**). \n
    - If supplementary details contradict the Standard Answer, assign a score of **0**. \n

    For below [Question, Standard Answer, Generated Answer] pair, return the following fields: \n
    - `score`: The evaluation score (either 1 or 0, do not return any other values). \n
    - `rationale`: A brief explanation of why the score was assigned. \n
    '''
    for question,s,g in zip(questions,sa,ga):
        user_prompt = f'''
        Here is the question-answer pair to evaluate: \n

        "Question": {question} \n
        "Standard Answer": {s} \n
        "Generated Answer": {g} \n


        Please evaluate and return the results. \n
        '''
        prompt = f"{judge_system_prompt} {user_prompt}"
        mess = [{
        "role": "user",
        "content": prompt
        }]
        prompts.append(mess)
    return prompts

def get_judge_prompt_gpt(data,ga):
    questions = [i["question"] for i in data]
    sa = [i["answer"] for i in data]
    prompts = []

    judge_system_prompt = '''
# Evaluation Task Description
You are a teacher assessing whether a [Generated Answer] correctly covers the core meaning of a [Standard Answer] for a given [Question]. 
The Generated Answer must fully address the question, just as the Standard Answer does. Follow these rules strictly:

## Scoring Criteria (Strictly 0 or 1)
1. **Semantic Match**:
   - If the Generated Answer **precisely matches** the meaning of the Standard Answer without significant divergence, assign a score of **1**.
   - If the Generated Answer **fails to address key elements** or **significantly diverges** in meaning, assign a score of **0**.

2. **Supplementary Information**:
   - Additional details are allowed **only if they do not conflict** with the Standard Answer.
   - Contradictions, factual errors, or misleading information result in a score of **0**.

## Evaluation Process
1. **Key Point Extraction**:
   - Extract core facts, entities, and logical relationships from the Generated Answer.
   - Compare these with the Standard Answer.
   - Identify missing points, contradictory statements, or factual errors.
   - Analyze whether the Generated Answer addresses the Question in the same way as the Standard Answer.

## Output Format (Strict JSON)
```json
{
  "score": 0|1,
  "rationale": "Brief explanation of why the score was assigned."
}'''

    for question,s,g in zip(questions,sa,ga):
        user_prompt = f'''
        Here is the question-answer pair to evaluate: \n

        "Question": {question} \n
        "Standard Answer": {s} \n
        "Generated Answer": {g} \n


        Please evaluate and return the results. \n
        '''


        prompts.append((judge_system_prompt, user_prompt))
    return prompts


def get_judge_response_4(system_prompt, user_prompt):
    completion = client.chat.completions.create(
    model="gpt-4o-mini",
    # model="gpt-3.5-turbo-0125",
    messages=[
        {"role": "developer", "content": f"{system_prompt}"},
        {"role": "user", "content": f"{user_prompt}"}
    ]
    )
    return completion.choices[0].message.content






def get_reward(context_qa_pairs,valid_set,cache_path, infer_llm, infer_sampling_params):
    cache_key = get_cache_key(context_qa_pairs)  
    reward_cache = load_reward_cache(cache_path)
    if cache_key in reward_cache:
        logger.info(f"Reuse performance gain {reward_cache[cache_key]} for cache key {cache_key} from reward cache")
        return reward_cache[cache_key]
        
    infer_prompt = get_infer_prompt(context_qa_pairs,valid_set)
    infer_response = get_infer_response(infer_llm,infer_sampling_params,infer_prompt)


    judge_prompts = get_judge_prompt_gpt(valid_set,infer_response)
    gpt4 = []
    for current_system, current_user in tqdm.tqdm(judge_prompts):
        gpt4_result = get_judge_response_4(current_system,current_user)
        gpt4.append(gpt4_result)

    
    # judge_prompts = get_judge_prompt(valid_set,infer_response)
    # judge_response = get_judge_response(judge_llm,judge_sampling_params,judge_prompts)
    count = 0
    for res in gpt4:
        lines = res.splitlines()
        for line in lines:
            if "score" in line and " 1" in line:
                # logger.info(lines)
                count+=1
                break
    performance_gain = round(count/len(valid_set),2)
    reward_cache[cache_key] = performance_gain

    append_reward_cache(cache_path,reward_cache)
    return performance_gain


def load_pu_model(model_path, device="cuda" if torch.cuda.is_available() else "cpu"):


    # model = TwoTowerModel(4096, 300, 0.5).to(device).float()
    model = AttentionMatchingModel(4096,300,4,0.5).to(device).float()
   
    model.load_state_dict(torch.load(model_path, map_location=device))
  
    model.eval()
    logger.info(f"PU Model loaded from {model_path}")
    return model
def run_trained_model(multi_agent, env, check_table,q,a):
    states = env.reset()
    done = False
    selected_data = [] 

    selected_questions = set()  

    while not done:
        actions = []

        for i in range(len(multi_agent.agents)):  
            deep_features = torch.tensor(states["pair_embeddings"], dtype=torch.float32).clone().detach()
            wide_features = torch.tensor(states["wide_features"], dtype=torch.float32).clone().detach()
            unlabeled_set = env.current_unlabeled_set
            annotator_e = env.annotator_embeddings

            action = multi_agent.act(i, deep_features, wide_features, unlabeled_set, annotator_e, selected_questions)

            if action[0] is not None:
                selected_questions.add(action[0])
                actions.append(action)

        logger.info(f"Selected actions: {actions}")
        selected_data.extend([[q[x],a[y]] for x,y in actions]) 

        next_states, rewards, done, _ = env.step(actions, check_table)

        states = next_states  

    return selected_data

def evaluate(rounds,test_set,q_emb, a_emb, total_budget, annotator_cost, pu_model,check_table, train_dic, valid_set, get_reward_fn,cache_file_path,q,a, infer_llm, judge_llm, infer_sampling_params, judge_sampling_params,model_path,capacity,pair_embedding_cache,matching_score_cache,question_distance_cache):
    win_rates = []  
    for round_idx in range(rounds):
        # env = CustomEnv(q_emb, a_emb, total_budget, annotator_cost, pu_model)
        env = CustomEnv(q_emb, a_emb, total_budget, annotator_cost, pu_model,check_table, train_dic, valid_set, get_reward_fn,cache_file_path,q,a,infer_llm, judge_llm, infer_sampling_params, judge_sampling_params,pair_embedding_cache,matching_score_cache,question_distance_cache)
        
        
        pair_dim = 100
        wide_dim = 4
        hidden_dim = 256
        num_agents = 10
        learning_rate = 0.001
        gamma = 0.99
        epsilon = 1.0 #need to be 1
        epsilon_decay = 0.955
        epsilon_min = 0.1
        multi_agent = MultiAgentDQN(num_agents, pair_dim, wide_dim, hidden_dim, learning_rate, gamma, epsilon, epsilon_decay, epsilon_min,pu_model,capacity)
        multi_agent.load_model(model_path)
        selected_data = run_trained_model(multi_agent, env, check_table,q,a)
        # Save data to dataframe

        df = pd.DataFrame(selected_data, columns=["Question", "Annotator"])
        selected_data_path =  os.path.join(os.path.dirname(model_path), f"our_method_selected_data_round_{round_idx+1}.csv")
        df.to_csv(selected_data_path, index=False)
        logger.info(f"Selected data saved to {selected_data_path}")

        # logger.info test win rate
        test_win_rate = get_reward(selected_data,test_set,cache_file_path, infer_llm, infer_sampling_params)
        logger.info(f"Test win rate in round {round_idx} is: {test_win_rate}")
        win_rates.append(test_win_rate)
    mean_win_rate = np.mean(win_rates)
    std_win_rate = np.std(win_rates)

    logger.info(f"Final win rate mean: {mean_win_rate:.2f}, std: {std_win_rate:.2f}")

    return mean_win_rate, std_win_rate
