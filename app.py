import  validators,streamlit as st
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_yt_dlp.youtube_loader import YoutubeLoaderDL
from yt_dlp import YoutubeDL
import os 
from urllib.parse import urlparse, parse_qs
from dotenv import load_dotenv
from langchain.docstore.document import Document
from youtube_transcript_api import YouTubeTranscriptApi
load_dotenv()
yta = YouTubeTranscriptApi()
#Set up Streamlit app
st.set_page_config(page_title="YouTube Summarizer with LangChain", page_icon="🎥")
st.title("Langchain YouTube Summarizer 🎥")
st.subheader("get a summary of your favorite youtube video")

#Grok API key 
groq_key = os.getenv("GROQ_API_KEY")

#initialize ChatGroq

llm = ChatGroq(model="Gemma2-9b-It",groq_api_key=groq_key)

url = st.text_input("Enter YouTube video URL", label_visibility="collapsed")

#initalize the prompt template 

prompt_template = """
Please provide a summary of the following content in 500 words or less
use bullet points if necessary and make it easy to read.
content: {text}""" 

prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

def extract_video_id(youtube_url): #extracts the video id from a youtube url 
    parsed = urlparse(youtube_url)
    if parsed.hostname == 'youtu.be':
        return parsed.path[1:]
    if parsed.hostname in ('www.youtube.com', 'youtube.com'):
        return parse_qs(parsed.query).get('v', [None])[0]
    return None
 

if st.button('Summarize'):
    ##validates the inputs
    if not url.strip():
        st.error("Please enter a YouTube video URL.")
    elif not validators.url(url):
         st.error("Please enter a valid URL.")
         
    else:
        try: 
            with st.spinner('Loading...'):
                # Loading the youtube content
                if "youtu" in url:
                    #loader = YoutubeLoader.from_youtube_url(url, add_video_info=False) 
                    video_id = extract_video_id(url)
                    transcript = yta.fetch(video_id=video_id, languages=['en'])
                    transcript_text = " ".join([entry.text for entry in transcript])
                    docs= [Document(page_content=transcript_text, metadata={"source": url})]
                   #loads website content if a non youtube url is provided
                else: 
                    loader = UnstructuredURLLoader(urls=[url], ssl_verify=False, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'})
                    docs = loader.load()
                #create the summary chain
                chain=load_summarize_chain( llm=llm,chain_type="stuff", prompt=prompt)
                output = chain.run(docs)
                st.success(output)
        except Exception as e: st.exception(f"An error occurred: {e}")
        