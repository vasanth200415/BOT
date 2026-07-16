from langchain_ollama import ChatOllama


# MODEL_NAME = "llama3.2:3b"
# class pullamma:
#     def ask_llama(question: str) -> str:
#         response = ollama.chat(
#             model=MODEL_NAME,
#             messages=[
#                 {
#                     "role": "system",
#                     "content": (
#                         "You are a helpful AI assistant. "
#                         "Give clear and simple answers."
#                     ),
#                 },
#                 {
#                     "role": "user",
#                     "content": question,
#                 },
#             ],
#         )

#         return response["message"]["content"]


def generate_response(prompt):

    llm = ChatOllama(
        model="llama3.2:1b",
        temperature=0,
        num_predict=100
    )

    response = llm.invoke(prompt)

    return response.content