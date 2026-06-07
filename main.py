import streamlit as st
import pandas as pd
import logging
import re
import io
import contextlib
from mymodel import QwenDataAnalyst

# Interaction logging
logging.basicConfig(filename='results_output.txt', level=logging.INFO, 
                    format='%(asctime)s - %(message)s', encoding='utf-8')

st.set_page_config(page_title="Autonomous AI Data Analyst", layout="wide")

# Cache model to prevent memory bloat on page refresh
@st.cache_resource
def load_ai_engine():
    return QwenDataAnalyst()

ai_engine = load_ai_engine()

st.title("Autonomous AI Data Analyst")
st.markdown("Localized, Secure Data Analysis via Intel XPU Acceleration")

col1, col2 = st.columns([1, 2])

with col1:
    uploaded_file = st.file_uploader("Step 1: Upload CSV", type=["csv"])

with col2:
    user_question = st.text_input("Step 2: Enter Analysis Request", placeholder="e.g., Calculate average age")
    analyze_btn = st.button("Run Analysis", type="primary")

if analyze_btn:
    if uploaded_file and user_question:
        with st.spinner("AI Agent is working..."):
            try:
                df = pd.read_csv(uploaded_file, sep=None, engine='python')
                columns_info = ", ".join([f"'{col}' ({dtype})" for col, dtype in zip(df.columns, df.dtypes)])
            except Exception as e:
                st.error(f"File Error: {e}")
                st.stop()

            # Contextual Prompt Construction
            system_prompt = (
                f"You are a Data Analyst. Dataframe 'df' columns: {columns_info}.\n"
                f"Write Python Pandas code to answer the user. Use print() for distinct results."
            )
            full_prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_question}<|im_end|>\n<|im_start|>assistant\n"
            
            ai_response = ai_engine.generate_code(full_prompt)
            
            # Extracting Python code from markdown blocks
            execution_result = "No executable code generated."
            code_match = re.search(r'```python\n(.*?)\n```', ai_response, re.DOTALL)
            
            if code_match:
                code_to_run = code_match.group(1)
                output_buffer = io.StringIO()
                try:
                    # Capture stdout from executed code
                    with contextlib.redirect_stdout(output_buffer):
                        exec(code_to_run, {'df': df, 'pd': pd})
                    
                    execution_result = output_buffer.getvalue().strip()
                except Exception as e:
                    execution_result = f"Runtime Error: {e}"

            st.success("Analysis Complete")
            # Using markdown code block to preserve multi-line output
            st.markdown(f"```\n{execution_result}\n```")
            
           # with st.expander("View Logic"):
           #     if code_match:
            #        st.code(code_match.group(1), language='python')
             #   else:
              #      st.text(ai_response)