import argparse
import os
import time
import json
import random
import importlib
import concurrent.futures
from importlib.resources import files
from openai import OpenAI, AzureOpenAI
from tqdm import tqdm

try:
    from anthropic import AnthropicVertex
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic module not available. Claude models will not work.")


class ClientAPI:
    def __init__(self, model="gpt-4.1", empId=None, iai_tag=None, api_key=None):
        if "gemini" in model:
            self.client = OpenAI(
                default_headers={"empId": empId, "iai-tag": iai_tag},
                api_key=api_key,
                base_url="https://iai.alibaba-inc.com/google"
                # 线上、预发推荐使用 http://iai.vipserver:7001/google
            )
        elif "gpt" in model:
            self.client = AzureOpenAI(
                default_headers={'empId': empId, 'iai-tag': iai_tag},
                api_key=api_key,
                # api_version='2025-04-01-preview',
                api_version='2024-10-01-preview',
                azure_endpoint='https://iai.alibaba-inc.com/azure',
                # 线上、预发推荐使用 http://iai.vipserver:7001/azure
            )
        elif 'deepseek-v3' in model or 'Qwen' in model:
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://iai.alibaba-inc.com/dashscope",
                # 线上、预发推荐使用 http://iai.vipserver:7001/dashscope
                default_headers={"empId": empId, "iai-tag": iai_tag}
            )
        elif 'Claude' in model:
            self.client = AnthropicVertex(
                base_url="https://iai.alibaba-inc.com/google",
                # 线上、预发推荐使用 http://iai.vipserver:7001/google
                region="global",
                project_id= "accio-gcp-claude",
                access_token=api_key,
                default_headers={"empId": empId, "iai-tag": iai_tag}
            )
        elif 'qwen' in model or 'qwq' in model:
            self.client = OpenAI(
                api_key=api_key,
                base_url="https://iai.alibaba-inc.com/dashscope",
                # 线上、预发推荐使用 http://iai.vipserver:7001/dashscope
                default_headers={"empId": empId, "iai-tag": iai_tag}
            )


        models = {
            "gpt-5": "gpt-5-0807",
            "gpt-5-mini": "gpt-5-mini-0807",
            "gpt-5-nano": "gpt-5-nano-0807",
            "gpt-5-chat": "gpt-5-chat-0807",
            "gpt-4.1": "gpt-4.1-0414",
            "gpt-4.1-mini": "gpt-4.1-mini-0414",
            "gpt-4o-1120": "gpt-4o-1120",
            # "gpt-4o-0806": "gpt-4o-0806",
            "gemini-2.5-flash": "google/gemini-2.5-flash",
            "gemini-2.5-pro": "google/gemini-2.5-pro",
            # Gemini 3 aliases (kept as separate names to match internal naming conventions in scripts)
            "gemini-3-flash": "google/gemini-3-flash-preview",
            # "gpt-o3-mini": "o3-mini-0131",
            # "gpt-o3":"o3-0416",
            "deepseek-v3": "deepseek-v3",
            "deepseek-v3.2": "deepseek-v3.2",
            "qwen3-235b-a22b-thinking-2507":"qwen3-235b-a22b-thinking-2507",
            "qwen3-235b-a22b-instruct-2507": "qwen3-235b-a22b-instruct-2507",
            "qwq-plus": "qwq-plus",
            "qwen-max": "qwen-max",
            "qwen-plus": "qwen-plus",
            "qwen3-max": "qwen3-max",
            "qwen2.5-72b-instruct": "qwen2.5-72b-instruct",
            "Claude-3.7-Sonnet": "anthropic.claude-3-7-sonnet-20250219-v1:0",
            "Claude-4-Sonnet": "claude-sonnet-4@20250514",
            "Claude-4-Opus": "claude-opus-4@20250514"
        }
        self.model = models[model]

    def _run_message_stream(self, messages):
        if "gemini-2.5" in self.model:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                max_tokens=10000,
                temperature=0.6,
                # optional
                extra_body={
                    "extra_body":{
                        "google":{
                            "thinking_config": {
                                "include_thoughts": True,
                                "thinking_budget": 1000
                            },
                            "thought_tag_marker": "think"
                        }
                    }
                }
            )
        elif 'claude' in self.model.lower():
            # AnthropicVertex 使用不同的API接口
            response = self.client.messages.create(
                model=self.model,
                max_tokens=10000,
                messages=messages,
                stream=True
            )

        elif 'qwen3' in self.model or 'qwq' in self.model:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                extra_body={
                    "enable_thinking": True
                },
            )
        else:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                stream=True,
                temperature=0.6,
                top_p=0.9
            )
        return response
    
    def _run_message(self, messages, args):
        if "gemini-2.5" in self.model:
            # print("run_messages:", messages)
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=False,
                max_tokens=10000,
                temperature=0.6,
                # reasoning_effort="high", #none, low, medium, high.
                # extra_body={"reasoning_efforts": None},
                # extra_body={
                #     "extra_body":{
                #         "google":{
                #             "thinking_config": {
                #                 "include_thoughts": True,
                #                 "thinking_budget": 1000
                #             },
                #             "thought_tag_marker": "think"
                #         }
                #     }
                # }
            )
            # print("response:",response)
            # res = [choice.message.content for choice in response.choices]
            # res = [response]
            return response
        elif "r1" in self.model:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                stream=False,
                temperature=0.6,
                top_p=0.95,
            )
            return ["<think>\n{}\n</think>\n{}".format(choice.message.reasoning_content, choice.message.content) for choice in response.choices]
        elif 'claude' in self.model.lower():
            # AnthropicVertex 使用不同的API接口
            response = self.client.messages.create(
                model=self.model,
                max_tokens=10000,
                messages=messages,
                stream=False
            )
            return response
        # elif "qwen3" in self.model:
        #     response = self.client.chat.completions.create(
        #         model=self.model,  #qwen-max
        #         messages=messages,
        #         tools=None,
        #         parallel_tool_calls=True,
        #         stream=False,
        #         extra_body={
        #             "enable_thinking": True
        #         }
        #     )
        #     return response
        elif 'gpt-5' in self.model:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages
            )
            return response
        else:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                stream=False,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens
            )
            # res = [choice.message.content for choice in response.choices]
            return response
