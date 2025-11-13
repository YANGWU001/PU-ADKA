import argparse
import puma
import logging
import pickle
import os
import json
import pandas as pd
from vllm import LLM
from vllm.sampling_params import SamplingParams
import time
import torch
import shutil
import tqdm
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Agent DQN Training for Active Learning")
    

    parser.add_argument("--data_dir", type=str, default="./data", help="Directory for dataset files")
    parser.add_argument("--model_dir", type=str, default="./multi_agent_model", help="Directory for saving models")
    parser.add_argument("--pu_model_path", type=str, default="./pu_result_final/pytorch_model.bin", help="Path to PU model")
    # parser.add_argument("--cache_file", type=str, default="./data/reward_cache.pkl", help="Path for reward cache file")
    parser.add_argument("--distance_cache_path", type=str, default="./data/question_distance_cache.pkl", help="Path for question distance cache file")



    parser.add_argument("--total_budget", type=int, default=100, help="Total budget for annotation")
    parser.add_argument("--annotator_cost", nargs="+", type=float, default=[0.5, 0.4, 0.3, 0.2, 0.1], help="Cost per annotator")


    parser.add_argument("--pair_dim", type=int, default=100, help="Dimensionality of pair embeddings")
    parser.add_argument("--wide_dim", type=int, default=4, help="Dimensionality of wide features")
    parser.add_argument("--hidden_dim", type=int, default=256, help="Hidden layer size in DQN")
    parser.add_argument("--num_agents", type=int, default=10, help="Number of agents")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate for DQN")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Initial exploration rate")
    parser.add_argument("--epsilon_decay", type=float, default=0.955, help="Epsilon decay factor")
    parser.add_argument("--epsilon_min", type=float, default=0.1, help="Minimum epsilon value")
    parser.add_argument("--confidence_threshold", type=float, default=0.7, help="Confidence threshold")


    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for training")
    parser.add_argument("--episodes", type=int, default=10000, help="Number of training episodes")
    parser.add_argument("--capacity", type=int, default=10000, help="Number of capacity in replay buffer")
    parser.add_argument("--start_train_buffer", type=int, default=500, help="Length of buffer before training")
    parser.add_argument("--eval_interval", type=int, default=30, help="Number of episodes between evaluations")
    parser.add_argument("--eval_rounds", type=int, default=1, help="Number of episodes between evaluations")

    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.model_dir, exist_ok=True)

    
    src_file = "./data/reward_cache.pkl" 

    dst_file = os.path.join(args.model_dir, os.path.basename(src_file))  
    if not os.path.exists(dst_file):
        shutil.copy2(src_file, dst_file)
        print(f"file saved to {dst_file}")
    else:
        print(f"file existed {dst_file}")


    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(f"{args.model_dir}/training.log"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("Log_start")


    with open(f"{args.data_dir}/training_question_embeddings_puma.pkl", "rb") as file:
        question_embeddings = pickle.load(file)
    with open(f"{args.data_dir}/author_embeddings_puma.pkl", "rb") as file:
        annotator_embeddings = pickle.load(file)


    with open(f"{args.data_dir}/validation.json", "r") as file:
        valid_set = [{"question": case["question"], "answer": case["answer"]} for case in json.load(file)]
    with open(f"{args.data_dir}/test.json", "r") as file:
        test_set = [{"question": case["question"], "answer": case["answer"]} for case in json.load(file)]
    

    with open(f"{args.data_dir}/train.json", "r") as file:
        train_dic = {case["question"]: case["answer"] for case in json.load(file)}
    check_table = pd.read_csv(f"{args.data_dir}/annotator_question_matching_final_check_table.csv")


    # question_list = check_table[(check_table["score"]==1) | (check_table["score"]==0.5)].question.unique().tolist()
    question_list = list(question_embeddings.keys())
    valid_train_dic = {}
    for key,value in train_dic.items():
        if key in question_list:
            valid_train_dic[key] = value

    valid_question_embeddings = {}
    for key,value in question_embeddings.items():
        if key in question_list:
            valid_question_embeddings[key] = value

    question_embeddings,train_dic = valid_question_embeddings, valid_train_dic



    pu_model = puma.load_pu_model(args.pu_model_path, device="cpu")

    infer_model_name = "meta-llama/Llama-2-7b-chat-hf"
    infer_sampling_params = SamplingParams(temperature=1.0, top_p=0.9,max_tokens=4096)
    infer_llm = LLM(
        model=infer_model_name,
        tensor_parallel_size=1, 
        disable_custom_all_reduce=True,
        gpu_memory_utilization = 0.95,
        dtype = "bfloat16"
    )

    judge_llm = "gpt"
    judge_sampling_params = "gpt"

    q = list(question_embeddings.keys())
    q_emb = list(question_embeddings.values())
    a = list(annotator_embeddings.keys())
    a_emb = list(annotator_embeddings.values())


    pair_embedding_cache = {}
    matching_score_cache = {}
    logger.info("pair_embeddings  wide_features...")

    for question_idx, question_embedding in tqdm.tqdm(enumerate(question_embeddings.values()),total=len(question_embeddings.values()),desc="计算matching score"):
        for annotator_idx, annotator_embedding in enumerate(annotator_embeddings.values()):
            pair_embedding, matching_score = puma.get_model_outputs(pu_model,question_embedding, annotator_embedding)
            pair_embedding_cache[(question_idx, annotator_idx)] = pair_embedding
            matching_score_cache[(question_idx, annotator_idx)] = matching_score

    logger.info("pair_embeddings  wide_features ")


    


 
    if not os.path.exists(args.distance_cache_path):

        question_distance_cache = {}
        logger.info("...")

        question_vectors = list(question_embeddings.values())

        for i, q1 in tqdm.tqdm(enumerate(question_vectors),total=len(question_vectors),desc=""):
            for j, q2 in enumerate(question_vectors):
                if i != j:
                    dist = np.linalg.norm(np.array(q1) - np.array(q2))
                    question_distance_cache[(i, j)] = dist

        logger.info("question")

      
        with open(args.distance_cache_path, "wb") as f:
            pickle.dump(question_distance_cache, f)

        logger.info("question")
    else:
    
        with open(args.distance_cache_path, "rb") as f:
            question_distance_cache = pickle.load(f)
        logger.info("")






    env = puma.CustomEnv(q_emb, a_emb, args.total_budget, args.annotator_cost, pu_model, check_table, train_dic, test_set, puma.get_reward, dst_file, q, a,infer_llm, judge_llm, infer_sampling_params, judge_sampling_params,pair_embedding_cache,matching_score_cache,question_distance_cache)


    multi_agent = puma.MultiAgentDQN(
        args.num_agents, args.pair_dim, args.wide_dim, args.hidden_dim,
        args.learning_rate, args.gamma, args.epsilon, args.epsilon_decay, args.epsilon_min, pu_model,args.capacity
    )


    multi_agent.init_high_confidence_pairs(question_emb=question_embeddings, annotator_emb=annotator_embeddings, threshold=args.confidence_threshold)


    for episode in range(args.episodes):
        multi_agent.curriculum_schedule(episode, args.episodes)
        start_time = time.time()
        logger.info(f"Current epoch is {episode}")

        states = env.reset()
        done = False
        selected_questions = set()

        while not done:
            actions = []
            original_to_state_idx = {original_idx: state_idx for state_idx, original_idx in enumerate(env.current_unlabeled_set)}

            for i in range(args.num_agents):
                deep_features = torch.tensor(states["pair_embeddings"], dtype=torch.float32).clone().detach()
                wide_features = torch.tensor(states["wide_features"], dtype=torch.float32).clone().detach()
                action = multi_agent.act(i, deep_features, wide_features, env.current_unlabeled_set, env.annotator_embeddings, selected_questions)

                if action[0] is not None:
                    selected_questions.add(action[0])
                    actions.append(action)

            logger.info(f"Actions: {actions}")

            next_states, rewards, done, _ = env.step(actions, check_table)
            logger.info(f"Done are: {done}")

            if not done:
           
                multi_agent.memorize(states, actions, rewards, next_states, done, original_to_state_idx)

                states = next_states

            
                logger.info(f"Replay buffer current length is: {len(multi_agent.replay_buffer.buffer)}")
                if len(multi_agent.replay_buffer.buffer) > args.start_train_buffer:
                    multi_agent.replay(args.batch_size)

        logger.info(f"Episode {episode + 1}/{args.episodes} completed in {time.time() - start_time:.2f} sec")


        if episode % args.eval_interval == 0:
            multi_agent.save_model(f"{args.model_dir}/multi_agent_dqn_trained.pth")
            mean_win_rate, std_win_rate = puma.evaluate(args.eval_rounds, test_set, q_emb, a_emb, args.total_budget, args.annotator_cost, pu_model, check_table, train_dic, test_set, puma.get_reward, dst_file, q, a,infer_llm, judge_llm, infer_sampling_params, judge_sampling_params,f"{args.model_dir}/multi_agent_dqn_trained.pth",args.capacity,pair_embedding_cache,matching_score_cache,question_distance_cache)
            logger.info(f"Episode {episode} | Win rate mean: {mean_win_rate:.2f}, Std: {std_win_rate:.2f}")


if __name__ == "__main__":
    main()
