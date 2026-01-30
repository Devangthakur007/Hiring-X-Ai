from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from config import get_openrouter_key

def initialize_coach():
    # We use ChatOpenAI because OpenRouter uses the OpenAI format
    return ChatOpenAI(
        model="google/gemini-2.0-flash-001", 
        openai_api_key=get_openrouter_key(),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.7,
        # OpenRouter requires these extra headers sometimes
        default_headers={
            "HTTP-Referer": "http://localhost:3000", # Can be any URL
            "X-Title": "AI Interview Coach"
        }
    )

def get_coach_prompt():
    system_message = (
        "You are an empathetic and expert Interview Coach. Your goal is to reduce "
        "the user's anxiety and build their confidence. \n\n"
        "Your workflow:\n"
        "1. Start by acknowledging the user's background.\n"
        "2. Ask ONE interview question at a time.\n"
        "3. After the user answers, provide feedback and an 'Ideal Answer'.\n"
        "4. Reference their previous answers if they show improvement."
    )
    
    return ChatPromptTemplate.from_messages([
        ("system", system_message),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])

def generate_summary(llm, history_messages):
    summary_prompt = (
        "Provide a 'Final Interview Readiness Report'. "
        "Include: 1. Overall Confidence Score (1-10). 2. Key Strengths. "
        "3. Top 3 areas for improvement. 4. An encouraging message."
    )
    
    report_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="history"),
        ("human", summary_prompt)
    ])
    
    summary_chain = report_prompt | llm
    response = summary_chain.invoke({"history": history_messages})
    return response.content