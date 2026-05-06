# from langchain.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Initialize the Ollama language model
llm = ChatOllama(model="qwen3.5:4b")

# Initialize the output parser
parser = StrOutputParser()

# Define the reusable prompt template
template = ChatPromptTemplate(
    [
        ("system", "You are an expert in {domain}."), 
        ("human", "Explain {concept} in two sentences."),
    ]
)

# Define the input values for the prompt
prompt_values = [
    {"domain": "Software Engineering", "concept": "python"}, 
    {"domain": "AI Engineering", "concept": "LangChain"}, 
    {"domain": "Data Science", "concept": "Tensorflow"},
]

# Build a chain with a prompt, a model, and StrOutputParser
chain = template | llm | parser

# Step 1
print("=" * 60)

# Step through each value manually
for value in prompt_values:
    # Fill the template
    filled = template.invoke(value)
    
    # Print the filled messages before passing to the LLM
    print(f"Filled prompt for: {value['domain']}")
    for message in filled.to_messages():
        print(f"  [{message.type.capitalize()}] {message.content}")

    # Pass the filled messages to the LLM
    # result = chain.invoke(value)
    print("Response (streaming)", end="")
    # returns chunks as they are generated
    # end="" prevents newline between chunks
    # flush=True forces immediate print
    for chunk in chain.stream(value): 
        print(chunk, end="", flush=True)

    print("-" * 60)

# Step 2
print("=" * 60)

# returns a list of strings
results = chain.batch(prompt_values)

for value, result in zip(prompt_values, results):
    print(f"{value['domain']} -> {value['concept']}")
    print(f" {result}")


# 
# ChatPromptTemplate, Build pipe and using StrOutputParser to avoid extract the text content from the model out manually
# 
# invoke ist für eine einzelne Eingabe, 
# batch für mehrere Eingaben gleichzeitig,
