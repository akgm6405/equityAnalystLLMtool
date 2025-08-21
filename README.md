1)Navigate to the project directory:

 cd 2_news_research_tool_project
  
  
2) Install the required dependencies using pip:
  
  pip install -r requirements.txt
  
  
3) Set up your OpenAI API key by creating a .env file in the project root and adding your API
    
	OPENAI_API_KEY=your_api_key_here


4) Run the Streamlit app by executing:
    
    streamlit run main.py


The web app will open in your browser.

On the sidebar, you can input URLs directly.

Initiate the data loading and processing by clicking "Process URLs."

Observe the system as it performs text splitting, generates embedding vectors, and efficiently indexes them using FAISS.

The embeddings will be stored and indexed using FAISS, enhancing retrieval speed.

The FAISS index will be saved in a local file path in pickle format for future use.

One can now ask a question and get the answer based on those news articles
