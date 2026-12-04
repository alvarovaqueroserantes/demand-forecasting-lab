import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from agents.inventory_agent import InventoryAgent
from utils.llm_client import LLMClient

def show():
    st.title("AI Settings")
    st.markdown("### Configure AI Agent System Prompt")
    
    # Get the default system prompt from InventoryAgent
    agent = InventoryAgent()
    default_prompt = agent.system_prompt
    
    # Visual header card
    st.markdown("""
    <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.5rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%); margin-bottom: 2rem;">
        <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 0.5rem 0;">AI Configuration</h4>
        <p style="color: #8B7355; font-size: 0.85rem; margin: 0; line-height: 1.6;">
            Customize how the AI agent analyzes data and generates forecasts. The system prompt defines the agent's behavior, 
            analysis methodology, and output format.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model information cards
    st.markdown("#### Model Information")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">AI Model</p>
            <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">Qwen 2.5 (7B)</h3>
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Advanced reasoning</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">Model Size</p>
            <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">4.7 GB</h3>
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0.25rem 0 0 0;">Downloaded locally</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style="border-left: 3px solid #5D4E37; padding-left: 1rem; background-color: #FAFAF8;">
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0; text-transform: uppercase;">Mode</p>
            <h3 style="color: #3E3328; margin: 0.25rem 0; font-weight: 300;">Pure LLM</h3>
            <p style="color: #8B7355; font-size: 0.7rem; margin: 0.25rem 0 0 0;">No ML models</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Capabilities section
    st.markdown("#### AI Capabilities")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; background-color: #FEFEFE;">
            <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1rem 0;">Core Functions</h4>
            <div style="display: flex; flex-direction: column; gap: 0.75rem;">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #5D4E37; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Pattern recognition in sales data</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #5D4E37; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Demand forecasting with confidence</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #5D4E37; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Trend and seasonality detection</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #5D4E37; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Risk assessment and mitigation</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; background-color: #FEFEFE;">
            <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1rem 0;">Output Features</h4>
            <div style="display: flex; flex-direction: column; gap: 0.75rem;">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #8B7355; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Day-by-day predictions</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #8B7355; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Confidence scoring (0-100%)</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #8B7355; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Actionable recommendations</span>
                </div>
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <div style="width: 6px; height: 6px; background-color: #8B7355; border-radius: 50%;"></div>
                    <span style="color: #3E3328; font-size: 0.85rem;">Spanish language support</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # System prompt editor
    st.markdown("#### System Prompt Editor")
    
    current_prompt = st.text_area(
        "Customize System Prompt",
        value=st.session_state.get('custom_system_prompt', default_prompt),
        height=350,
        help="Define how the AI agent should analyze data and generate forecasts",
        label_visibility="collapsed"
    )
    
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        if st.button("Save Changes", type="primary"):
            st.session_state.custom_system_prompt = current_prompt
            st.success("✓ System prompt updated")
    
    with col2:
        if st.button("Reset to Default"):
            st.session_state.custom_system_prompt = default_prompt
            st.success("✓ Reset to default")
            st.rerun()
    
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Test interface
    st.markdown("#### Test AI Agent")
    
    test_query = st.text_area(
        "Test Query",
        value="Analiza un producto con ventas promedio de 100 unidades/día, tendencia creciente, y alta estacionalidad. Proporciona un pronóstico de 7 días.",
        height=80,
        help="Send a test query to verify the AI agent works correctly"
    )
    
    if st.button("Run Test Analysis"):
        with st.spinner("Testing AI agent..."):
            try:
                llm = LLMClient(model_name="qwen2.5:7b")
                prompt_to_use = st.session_state.get('custom_system_prompt', default_prompt)
                full_prompt = f"{prompt_to_use}\n\n{test_query}"
                response = llm.generate_response(full_prompt)
                
                if response:
                    st.markdown("**AI Response:**")
                    st.markdown(f"""
                    <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.5rem; background-color: #F5F5DC; 
                                color: #3E3328; line-height: 1.6; white-space: pre-wrap; font-family: 'Courier New', monospace; font-size: 0.85rem;">
{response}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.error("No response from AI. Ensure Ollama is running: ollama run qwen2.5:7b")
            except Exception as e:
                st.error(f"Test failed: {str(e)}")
    
    st.markdown("<div style='margin: 2rem 0;'></div>", unsafe_allow_html=True)
    
    # Best practices guide
    with st.expander("System Prompt Best Practices"):
        st.markdown("""
        <div style="color: #3E3328; line-height: 1.8;">
            <h4 style="color: #5D4E37; font-weight: 300;">Creating Effective System Prompts</h4>
            
            <p style="margin-top: 1rem;"><strong style="color: #5D4E37;">1. Define Role Clearly</strong><br>
            Specify the AI's expertise and identity<br>
            Example: "You are an expert inventory analyst..."</p>
            
            <p><strong style="color: #5D4E37;">2. Specify Methodology</strong><br>
            Outline the analysis steps to follow<br>
            Example: "First analyze patterns, then consider external factors..."</p>
            
            <p><strong style="color: #5D4E37;">3. Structured Output</strong><br>
            Define expected response format<br>
            Use sections: Summary, Analysis, Recommendations</p>
            
            <p><strong style="color: #5D4E37;">4. Set Constraints</strong><br>
            Define what to ALWAYS do and NEVER do<br>
            Example: "NEVER claim 100% confidence"</p>
            
            <p><strong style="color: #5D4E37;">5. Include Examples</strong><br>
            Provide few-shot examples when possible<br>
            Show desired output format</p>
        </div>
        """, unsafe_allow_html=True)
