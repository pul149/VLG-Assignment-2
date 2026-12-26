import json
from pathlib import Path
from cs336_alignment.vllm_utils import VLLMServer
from cs336_alignment.drgrpo_grader import question_only_reward_fn,r1_zero_reward_fn

def load_data(file_path):
    data=[]
    with open(file_path,"r",encoding='utf-8') as f:
        i=0
        for line in f:
            data.append(json.loads(line))
            ground_truth=data[i]["answer"].split("####")[1].strip()
            data[i]["answer"]=ground_truth
            i+=1

        return data


    
def format(data,file_path):
    with open(file_path,"r",encoding='utf-8') as f:
        text=f.read()

    output=[]
    for qna in data:
        output.append(text.format(question=qna["question"]))
    return output    




def generate(server,prompts,prompt_type):
    sampling_params={"temperature":1.0,"top_p":1.0,"max_tokens":512,"n":1,"seed":0}

    if prompt_type in ["r1_zero","r1_zero_three_shot_gsm8k"]:
        sampling_params['stop'] = ["</answer>"]
        sampling_params['include_stop_str_in_output'] = True


    return server.generate_completions(prompts,sampling_params)   

def evaluate(data,completions,prompt_type):
    ground_truth=[]
    for qna in data:
        ground_truth.append(qna["answer"])

    output=[]
    for i in range(len(ground_truth)):
        
        if prompt_type=="question_only":
            output.append(question_only_reward_fn(completions[i].text,ground_truth[i]))

        else:
            output.append(r1_zero_reward_fn(completions[i].text,ground_truth[i]))

    return output        



data=load_data("data/gsm8k/test.jsonl")
server=VLLMServer(model_id="allenai/OLMo-2-0425-1B",gpu=0,seed=0,gpu_memory_utilization=0.8)
server.start()

prompt_types=["question_only","r1_zero","r1_zero_three_shot_gsm8k"]

for prompt_type in prompt_types:
    file_path=f"cs336_alignment/prompts/{prompt_type}.prompt"
    prompts=format(data,file_path)
    completions=generate(server,prompts,prompt_type)
    results=evaluate(data,completions,prompt_type)

    with open(f"{prompt_type}_results.jsonl","w",encoding="utf-8") as f:
        for i in range(len(data)):
            output={"prompt":prompts[i],"response":completions[i].text,"ground_truth":data[i]["answer"],"format_reward":results[i]["format_reward"],"answer_reward":results[i]["answer_reward"]}
            f.write(json.dumps(output)+"\n")                    