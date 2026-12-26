#needed some help in this one

from typing import Literal
import torch
from transformers import PreTrainedTokenizer,PreTrainedModel
from torch.optim import Optimizer
from typing import Callable
import torch.nn.utils

def compute_rollout_rewards(
reward_fn: Callable[[str, str], dict[str, float]],
rollout_responses: list[str],
repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:

    rewards=[]
    format_rewards=[]

    for i in range(len(rollout_responses)):
        rewards.append(reward_fn(rollout_responses[i],repeated_ground_truths[i])["reward"])
        format_rewards.append(reward_fn(rollout_responses[i],repeated_ground_truths[i])["format_reward"])
        

    rewards_tensor=torch.tensor(rewards)
    mean1=torch.mean(rewards_tensor).item()
    format_rewards_tensor=torch.tensor(format_rewards)
    mean2=torch.mean(format_rewards_tensor).item()  
    meta_data={"mean_reward":mean1,"mean_format_reward":mean2}

    return rewards_tensor,meta_data


def compute_group_normalized_rewards(
raw_rewards: torch.Tensor,
group_size: int,
baseline: Literal["mean", "none"] = "mean",
advantage_eps: float = 1e-6,
advantage_normalizer: Literal["std", "none", "mean"] = "std",
):

    grouped_rewards=raw_rewards.reshape(-1,group_size)

    means=torch.mean(grouped_rewards,dim=1,keepdim=True)
    stds=torch.std(grouped_rewards,dim=1,keepdim=True)
    if baseline=="mean":
        normalized_rewards=(grouped_rewards-means)
    else:
        normalized_rewards=(grouped_rewards)

    if advantage_normalizer=="std":
        normalized_rewards=normalized_rewards/(stds+advantage_eps)
    if advantage_normalizer=="mean":
        normalized_rewards=normalized_rewards/(means+advantage_eps)



    output=normalized_rewards.flatten()
    mean=torch.mean(raw_rewards).item()
    std=torch.std(raw_rewards).item()

    meta_data={"mean reward":mean,"reward std":std}

    return output,meta_data





def compute_policy_gradient_loss(
raw_rewards_or_advantages: torch.Tensor,
policy_log_probs: torch.Tensor,
importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
old_log_probs: torch.Tensor | None = None,
cliprange: float | None = None,
response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:


    advantages=raw_rewards_or_advantages.reshape(-1,1)

    output=-advantages*policy_log_probs
    return output,{}



def aggregate_loss_across_microbatch(
per_token_policy_gradient_loss: torch.Tensor,
mask: torch.Tensor,
loss_normalization: Literal["sequence", "constant"] = "sequence",
normalization_constant: int | None = None,
) -> torch.Tensor:

    
    masked_loss=mask*per_token_policy_gradient_loss

    if loss_normalization=="sequence":
        avg=torch.sum(masked_loss,dim=1)/torch.sum(mask,dim=1)
        return torch.mean(avg)
    else:
        return torch.sum(masked_loss)/normalization_constant






def tokenize_prompt_and_output(
prompt_strs: list[str],
output_strs: list[str],
tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    prompt_output_lens=[]
    prompt_tokens=[]
    output_tokens=[]
    for i in range(len(prompt_strs)):
        prompt_tokens.append(tokenizer.encode(prompt_strs[i],add_special_tokens=False))
        output_tokens.append(tokenizer.encode(output_strs[i],add_special_tokens=False))
        prompt_output_lens.append(len(prompt_tokens[i])+len(output_tokens[i]))

    input_ids=torch.full((len(prompt_strs),max(prompt_output_lens)),tokenizer.pad_token_id,dtype=torch.long)
    response_mask=torch.zeros((len(prompt_strs),max(prompt_output_lens)),dtype=torch.bool)
    for i in range(len(prompt_strs)):
        for j in range(max(prompt_output_lens)):

            if j>=prompt_output_lens[i]:
                break
            if j<len(prompt_tokens[i]):
                input_ids[i,j]=prompt_tokens[i][j]
            else:
                input_ids[i,j]=output_tokens[i][j-len(prompt_tokens[i])]  
                response_mask[i,j]=True

    return {
        "input_ids": input_ids[:,:-1],
        "labels": input_ids[:,1:],
        "response_mask": response_mask[:,1:]
            }       



def get_response_log_probs(
model: PreTrainedModel,
input_ids: torch.Tensor,
labels: torch.Tensor,
return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    logits=model(input_ids).logits
    logprobs=torch.log_softmax(logits,dim=-1)
    labels=labels.unsqueeze(-1)
    selected_logprobs=torch.gather(logprobs,dim=-1,index=labels)
    selected_logprobs=selected_logprobs.squeeze(-1)
    if return_token_entropy==True:
        entropy= -torch.sum(logprobs*torch.exp(logprobs),dim=-1)
        return {"log_probs":selected_logprobs,"token_entropy":entropy}
    return {"log_probs":selected_logprobs}




def grpo_train_step(
model: PreTrainedModel,
tokenizer: PreTrainedTokenizer,
optimizer: Optimizer,
gradient_accumulation_steps: int,
max_grad_norm: float | None,
reward_fn: Callable[[str, str], dict[str, float]],
repeated_prompts: list[str],
rollout_responses: list[str],
repeated_ground_truths: list[str],
group_size: int,
# Reward normalization
baseline: Literal["mean", "none"] = "mean",
advantage_eps: float = 1e-6,
advantage_normalizer: Literal["std", "none", "mean"] = "std",
# Importance reweighting and clipping
importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
old_log_probs: torch.Tensor | None = None,
cliprange: float | None = None,
# Loss normalization
loss_normalization: Literal["sequence", "constant"] = "sequence",
normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    model.train()
    device=next(model.parameters()).device
    optimizer.zero_grad()

    rollout_rewards,meta_data1=compute_rollout_rewards(reward_fn,rollout_responses,repeated_ground_truths)
    group_normalized_rewards,meta_data2=compute_group_normalized_rewards(rollout_rewards,group_size,baseline=baseline,advantage_eps=advantage_eps,advantage_normalizer=advantage_normalizer)
    micro_batch_size=len(rollout_responses)//gradient_accumulation_steps
    total_loss=torch.tensor(0.0,device=device)
    total_entropy=torch.tensor(0.0,device=device)
    total_tokens=torch.tensor(0,device=device)
    for i in range(gradient_accumulation_steps):
        start=i*micro_batch_size
        end=start+micro_batch_size

        tokens=tokenize_prompt_and_output(repeated_prompts[start:end],rollout_responses[start:end],tokenizer)
        input_ids=tokens["input_ids"].to(device)
        labels=tokens["labels"].to(device)
        response_mask=tokens["response_mask"].to(device)
        advantages=group_normalized_rewards[start:end].to(device)

        keep=[]
        for i in range(len(advantages)):
            if advantages[i]==0:
                keep.append(False)
            else:
                keep.append(True)

        if not any(keep):
            continue

        input_ids=input_ids[keep]
        labels=labels[keep]
        advantages=advantages[keep]
        response_mask=response_mask[keep]        

        output=get_response_log_probs(model,input_ids,labels,return_token_entropy=True)
        log_probs=output["log_probs"]
        entropy=output["token_entropy"]

        total_entropy+=(entropy.detach()*response_mask).sum()
        total_tokens+=response_mask.sum()

        policy_gradient_loss,meta_data3=compute_policy_gradient_loss(advantages,log_probs,response_mask=response_mask,cliprange=cliprange,importance_reweighting_method=importance_reweighting_method)
        aggregated_loss=aggregate_loss_across_microbatch(policy_gradient_loss,response_mask,loss_normalization=loss_normalization,normalization_constant=normalization_constant)

        if loss_normalization=="sequence":
            loss=aggregated_loss*(len(advantages)/micro_batch_size)/gradient_accumulation_steps
        else:
            loss=aggregated_loss

        loss.backward()
        total_loss+=loss.detach()

    if max_grad_norm is not None:
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm)
    else:
        grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"))    
    optimizer.step()  
    optimizer.zero_grad()

    metadata={**meta_data1,"loss":total_loss.item(),"grad_norm":grad_norm.item()}
    return total_loss,metadata