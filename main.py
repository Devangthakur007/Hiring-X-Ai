import time
from agent_logic import initialize_coach, get_coach_prompt, generate_summary
from langchain_community.chat_message_histories import ChatMessageHistory

# Memory storage
history = ChatMessageHistory()

def start_coaching_session():
    print("--- 🤖 Welcome to Agent Architect's Interview Coach ---")
    
    role = input("Target Job Role: ")
    exp = input("Years of Experience: ")
    job_desc = input("Key Skills/Job Description: ")

    llm = initialize_coach()
    prompt_template = get_coach_prompt()
    chain = prompt_template | llm

    current_input = (
        f"I am interviewing for a {role} position with {exp} years of experience. "
        f"Focus: {job_desc}. Let's begin."
    )
    
    while True:
        # Give OpenRouter a 1-second breather to avoid any rate limits
        time.sleep(1)
        print("\n" + "="*30)
        print("🤖 COACH IS THINKING...")
        
        try:
            response = chain.invoke({
                "input": current_input,
                "history": history.messages
            })

            history.add_ai_message(response.content)
            print(f"\nCoach: {response.content}\n")
            
            user_answer = input("Your Answer (or type 'quit'): ")
            
            if user_answer.lower() == 'quit':
                print("\n📊 FINAL REPORT:")
                print(generate_summary(llm, history.messages))
                break
                
            history.add_user_message(user_answer)
            current_input = user_answer

        except Exception as e:
            print(f"⚠️ An error occurred: {e}")
            break

if __name__ == "__main__":
    start_coaching_session()