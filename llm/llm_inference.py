from ollama import chat, ChatResponse
from .TEMPLATE import TEMPLATE

class LLMInference:
    TEMPLATE = TEMPLATE

    def __init__(self, model: str = "qwen2.5:14b", verbose: bool = False):
        self.model = model
        self.verbose = verbose

    def build_prompt(self, column_index, table, possible_answers, domain, col_data) -> str:
        #print("possible_answers:", possible_answers)

        if isinstance(possible_answers, str):
            possible_answers = possible_answers.split("+")

        return self.TEMPLATE.format(
            column_index=column_index,
            table=table,
            possible_answers=", ".join(possible_answers),
            domain=domain,
            col_data=col_data,
        )

    def predict(self, column_index, table, possible_answers,domain, col_data) -> str:
        prompt = self.build_prompt(column_index, table, possible_answers, domain, col_data)
        #print("Prompt sent to LLM:", prompt)  # Debugging line
        # if self.verbose:
        #     print(prompt)

        response: ChatResponse = chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            think=False,                      # skip reasoning, answer directly
            options={"num_ctx": 16384, "temperature": 0.0, "seed": 42,},
        )
        answer = response.message.content.strip()
        #print("------ LLM Response:", answer)  # Debugging line

        # Optional: snap the output to one of the allowed answers
        for option in possible_answers:
            if option.lower() == answer.lower():
                return option
        return answer  # model went off-script; return raw output


# # usage
# llm = LLMInference(model="qwen2.5:14b", verbose=False)
# result = llm.predict(
#     column_index=2,
#     table="| name | age | city |\n| Ann | 30 | Athens |",
#     possible_answers="name+age+city+country+nope",
#     domain="people",
# )
# print(result)