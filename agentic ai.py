from google import genai

# Initialize the Gemini Client
client = genai.Client(api_key="AIzaSyD1F-WXe6r_GZDqCc95BB1nM9iOnzgE2TM")

def start_chatbot():
    print("--- Welcome to your AI Chatbot ---")
    print("Type 'exit' or 'quit' to stop the conversation.\n")
    
    # Start a chat session to maintain history
    # Using gemini-2.0-flash for best performance
    chat = client.chats.create(model="gemini-flash-lite-latest")
    
    while True:
        try:
            user_input = input("You: ")
            
            if user_input.lower() in ['exit', 'quit']:
                print("Chatbot: Goodbye!")
                break
            
            if not user_input.strip():
                continue
                
            # Send message to AI
            response = chat.send_message(user_input)
            print(f"\nAI: {response.text}\n")
            
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                print("\nError: API Quota exceeded. Please wait a minute and try again.\n")
            else:
                print(f"\nError: {e}\n")

if __name__ == "__main__":
    start_chatbot()
