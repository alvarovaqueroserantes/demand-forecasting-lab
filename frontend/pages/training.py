import streamlit as st
import pandas as pd
import os
import sys
from streamlit_echarts import st_echarts
from datetime import datetime
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from preprocessing.loader import load_data, clean_data
from preprocessing.features import create_features
from agents.advanced_orchestrator import AdvancedOrchestratorAgent


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_").replace("/", "_") for c in df.columns]
    return df


def show():
    st.title("AI Forecasting Platform")
    st.markdown("### Advanced Demand Prediction for Acme Retail")

    # Header card with platform info
    st.markdown(
        """
    <div style="border: 1px solid #C9B8A8; border-radius: 2px; padding: 1.5rem; background: linear-gradient(135deg, #FFFFFF 0%, #F5F5DC 100%); margin-bottom: 2rem;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 0.5rem 0;">AI-Powered Forecasting</h4>
                <p style="color: #8B7355; font-size: 0.85rem; margin: 0; line-height: 1.6;">
                    Generate precise demand forecasts using a hybrid ensemble (Prophet + ML lag features + LSTM),
                    calibrated uncertainty intervals, and AI governance for reporting and anomaly detection.
                </p>
            </div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Forecast Configuration")

    # Load data for selectors
    data_path = os.path.join(os.path.dirname(__file__), "..", "..", "datasets", "retail_store_inventory.csv")
    stores = ["All"]
    products = ["All"]

    if os.path.exists(data_path):
        df_meta = pd.read_csv(data_path)
        df_meta = _standardize_columns(df_meta)

        if "store_id" in df_meta.columns:
            stores = ["All"] + sorted(df_meta["store_id"].astype(str).unique().tolist())
        if "product_id" in df_meta.columns:
            products = ["All"] + sorted(df_meta["product_id"].astype(str).unique().tolist())

    # Selection Controls in styled container
    st.markdown(
        """
    <div style="background-color: #FEFEFE; border: 1px solid #E8D7C3; border-radius: 2px; padding: 1.5rem; margin-bottom: 1.5rem;">
        <h4 style="color: #5D4E37; font-weight: 300; margin: 0 0 1.5rem 0; font-size: 1rem;">Analysis Parameters</h4>
    """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_store = st.selectbox("Target Store", stores, help="Select specific store location")

    with col2:
        selected_product = st.selectbox("Target Product", products, help="Select product to forecast")

    with col3:
        forecast_options = {
            "7 Days (1 Week)": 7,
            "14 Days (2 Weeks)": 14,
            "30 Days (1 Month)": 30,
            "60 Days (2 Months)": 60,
            "90 Days (1 Quarter)": 90,
        }
        selected_horizon = st.selectbox(
            "Forecast Horizon",
            options=list(forecast_options.keys()),
            index=2,  # Default to 30 days
            help="Select prediction timeframe",
        )
        forecast_days = forecast_options[selected_horizon]

    st.markdown("</div>", unsafe_allow_html=True)

    # Action Area with Model Info
    col1, col2 = st.columns([1, 3])

    with col2:
        st.markdown(
            """
        <div style="display: flex; align-items: center; height: 100%; padding-top: 0.25rem; gap: 2rem;">
            <div style="display: flex; align-items: center; gap: 0.5rem;">
                <div style="width: 6px; height: 6px; background-color: #5D4E37; border-radius: 50%;"></div>
                <span style="color: #5D4E37; font-size: 0.85rem; letter-spacing: 0.5px;">ENSEMBLE: <strong style="color: #3E3328;">Prophet + ML Lag + LSTM</strong></span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem;">
                <div style="width: 6px; height: 6px; background-color: #8B7355; border-radius: 50%;"></div>
                <span style="color: #5D4E37; font-size: 0.85rem; letter-spacing: 0.5px;">UNCERTAINTY: <strong style="color: #3E3328;">Conformal Intervals</strong></span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem;">
                <div style="width: 6px; height: 6px; background-color: #C9B8A8; border-radius: 50%;"></div>
                <span style="color: #5D4E37; font-size: 0.85rem; letter-spacing: 0.5px;">MODE: <strong style="color: #2E7D32;">AGENTIC REPORTING</strong></span>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col1:
        start_forecast = st.button("Generate Forecast", type="primary", use_container_width=True)

    st.markdown("<div style='margin-bottom: 2rem;'></div>", unsafe_allow_html=True)

    if start_forecast:
        with st.spinner("[AI] Running Hybrid Ensemble + Backtest Calibration..."):
            try:
                # Load and prepare data
                df = load_data(data_path)
                df = clean_data(df)
                df = create_features(df)

                # Build a focused query (for reporting)
                query_parts = []
                if selected_product != "All":
                    query_parts.append(f"product {selected_product}")
                else:
                    query_parts.append("all products")

                if selected_store != "All":
                    query_parts.append(f"in store {selected_store}")

                user_query = (
                    f"Analyze the sales history for {' '.join(query_parts)} and provide a detailed forecast for the next "
                    f"{forecast_days} days. I need to understand trend, risks, uncertainty, and recommended actions."
                )

                # Initialize new orchestrator
                orchestrator = AdvancedOrchestratorAgent(model_name="qwen2.5:7b")

                # Execute forecasting (store_id required; if All, pick a default store if available)
                store_for_backend = selected_store
                if store_for_backend == "All":
                    if "store_id" in df.columns and len(df["store_id"].unique()) > 0:
                        store_for_backend = str(df["store_id"].unique()[0])
                    else:
                        store_for_backend = "S001"

                result = orchestrator.process_forecast_request(
                    user_query=user_query,
                    df=df,
                    store_id=store_for_backend,
                    horizon=forecast_days,
                    run_backtest=True,
                )

                if result.get("status") != "success":
                    st.error(f"Analysis failed: {result.get('error', 'Unknown error')}")
                    if result.get("final_report"):
                        st.info(result["final_report"])
                    return

                st.success("[SUCCESS] Hybrid Ensemble Forecast Generated Successfully")

                # Extract outputs (new schema)
                final_report = result.get("final_report", "")
                forecast = result.get("forecast", {}) or {}
                backtest = result.get("backtest", None)

                forecast_dates = forecast.get("dates", [])
                forecast_values = forecast.get("yhat", [])
                lower = forecast.get("lower", [])
                upper = forecast.get("upper", [])
                weights_by_bucket = forecast.get("weights_by_bucket", {})

                # Display Final Orchestrated Report
                st.markdown("### [REPORT] Final Analysis Report (Hybrid Ensemble)")
                st.markdown(
                    f"""
                <div style="background-color: #F5F5DC;
                            padding: 2rem;
                            border-radius: 4px;
                            border-left: 4px solid #5D4E37;
                            color: #3E3328;
                            line-height: 1.8;
                            font-family: 'Georgia', serif;
                            white-space: pre-wrap;
                            font-size: 14px;">
{final_report}
                </div>
                """,
                    unsafe_allow_html=True,
                )

                # Prepare historical data for visualization
                viz_df = df.copy()
                if selected_store != "All" and "store_id" in viz_df.columns:
                    viz_df = viz_df[viz_df["store_id"].astype(str) == str(selected_store)]
                if selected_product != "All" and "product_id" in viz_df.columns:
                    viz_df = viz_df[viz_df["product_id"].astype(str) == str(selected_product)]

                if "date" in viz_df.columns:
                    viz_df["date"] = pd.to_datetime(viz_df["date"])

                if viz_df.empty or "units_sold" not in viz_df.columns or "date" not in viz_df.columns:
                    st.warning("Not enough data to visualize historical series for the selected filters.")
                else:
                    daily_sales = viz_df.groupby("date")["units_sold"].sum().reset_index()
                    daily_sales = daily_sales.sort_values("date")

                    historical_dates = daily_sales["date"].dt.strftime("%Y-%m-%d").tolist()
                    historical_values = daily_sales["units_sold"].astype(float).tolist()

                    if forecast_values and forecast_dates:
                        st.markdown("---")
                        st.markdown("### [CHART] Hybrid Ensemble Forecast Visualization")
                        st.caption("Historical vs Ensemble Forecast with Calibrated Confidence Intervals")

                        display_days = min(60, len(historical_dates))
                        hist_start_idx = max(0, len(historical_dates) - display_days)

                        all_dates = historical_dates[hist_start_idx:]
                        hist_data = historical_values[hist_start_idx:]

                        combined_dates = all_dates + forecast_dates

                        series_data = [
                            {
                                "name": "Historical Data",
                                "type": "line",
                                "data": hist_data + [None] * len(forecast_dates),
                                "lineStyle": {"color": "#5D4E37", "width": 2},
                                "itemStyle": {"color": "#5D4E37"},
                                "symbol": "circle",
                                "symbolSize": 4,
                            },
                            {
                                "name": "Ensemble Forecast",
                                "type": "line",
                                "data": [None] * (len(hist_data) - 1)
                                + [historical_values[-1]]
                                + forecast_values,
                                "lineStyle": {"color": "#8B7355", "width": 2, "type": "solid"},
                                "itemStyle": {"color": "#8B7355"},
                                "symbol": "circle",
                                "symbolSize": 4,
                            },
                        ]

                        legend_data = ["Historical Data", "Ensemble Forecast"]

                        # Confidence interval band (area between bounds)
                        if (
                            lower
                            and upper
                            and len(lower) == len(upper) == len(forecast_values) == len(forecast_dates)
                        ):
                            series_data.append(
                                {
                                    "name": "Lower Bound",
                                    "type": "line",
                                    "data": [None] * (len(hist_data) - 1)
                                    + [historical_values[-1]]
                                    + lower,
                                    "lineStyle": {"opacity": 0},
                                    "symbol": "none",
                                    "stack": "confidence",
                                }
                            )
                            series_data.append(
                                {
                                    "name": "Upper Bound",
                                    "type": "line",
                                    "data": [None] * (len(hist_data) - 1)
                                    + [historical_values[-1]]
                                    + upper,
                                    "lineStyle": {"opacity": 0},
                                    "symbol": "none",
                                    "areaStyle": {"opacity": 0.20},
                                    "stack": "confidence",
                                }
                            )
                            legend_data.append("Confidence Interval")

                        option = {
                            "title": {
                                "text": f"Hybrid Ensemble Forecast - {forecast_days} Day Horizon",
                                "left": "center",
                                "textStyle": {"color": "#3E3328", "fontSize": 16, "fontWeight": "normal"},
                            },
                            "tooltip": {
                                "trigger": "axis",
                                "backgroundColor": "rgba(255, 255, 255, 0.95)",
                                "borderColor": "#8B7355",
                                "textStyle": {"color": "#3E3328"},
                            },
                            "legend": {"data": legend_data, "top": "30", "textStyle": {"color": "#3E3328"}},
                            "grid": {
                                "left": "3%",
                                "right": "4%",
                                "bottom": "10%",
                                "top": "20%",
                                "containLabel": True,
                            },
                            "xAxis": {
                                "type": "category",
                                "data": combined_dates,
                                "boundaryGap": False,
                                "axisLine": {"lineStyle": {"color": "#8B7355"}},
                                "axisLabel": {"color": "#5D4E37", "rotate": 45},
                            },
                            "yAxis": {
                                "type": "value",
                                "name": "Units",
                                "nameTextStyle": {"color": "#5D4E37"},
                                "axisLine": {"lineStyle": {"color": "#8B7355"}},
                                "axisLabel": {"color": "#5D4E37"},
                                "splitLine": {"lineStyle": {"color": "#E8D7C3", "type": "dashed"}},
                            },
                            "series": series_data,
                            "dataZoom": [{"type": "inside", "start": 0, "end": 100}],
                        }

                        st_echarts(options=option, height="400px")

                        # Summary metrics from Ensemble forecast
                        st.markdown("### [METRICS] Summary Metrics (Ensemble)")
                        col1, col2, col3, col4 = st.columns(4)

                        with col1:
                            total = sum(forecast_values)
                            st.metric("Total Forecast", f"{total:.0f} units")

                        with col2:
                            avg = (sum(forecast_values) / len(forecast_values)) if forecast_values else 0
                            st.metric("Daily Average", f"{avg:.0f} units")

                        with col3:
                            peak_idx = forecast_values.index(max(forecast_values)) if forecast_values else 0
                            peak_date = forecast_dates[peak_idx] if forecast_dates else "N/A"
                            st.metric("Peak Day", peak_date[5:] if peak_date != "N/A" else "N/A")

                        with col4:
                            trend_pct = (
                                ((forecast_values[-1] / forecast_values[0]) - 1) * 100
                                if forecast_values and forecast_values[0] > 0
                                else 0
                            )
                            st.metric("Trend", f"{trend_pct:+.1f}%")

                        # Backtest performance and weights
                        st.markdown("---")
                        with st.expander("Model Performance (Backtest)"):
                            if isinstance(backtest, dict) and "backtests" in backtest:
                                bt = backtest["backtests"]
                                rows = []
                                for model_name, info in bt.items():
                                    m = info.get("avg_metrics", {}) if isinstance(info, dict) else {}
                                    rows.append(
                                        {
                                            "model": model_name,
                                            "WAPE": m.get("WAPE"),
                                            "sMAPE": m.get("sMAPE"),
                                            "RMSE": m.get("RMSE"),
                                            "MAE": m.get("MAE"),
                                            "folds": info.get("n_folds"),
                                        }
                                    )
                                df_bt = pd.DataFrame(rows)
                                if not df_bt.empty and "WAPE" in df_bt.columns:
                                    df_bt = df_bt.sort_values("WAPE")
                                st.dataframe(df_bt, use_container_width=True)
                            else:
                                st.info("Not enough history to run backtesting (or backtest disabled).")

                        with st.expander("Ensemble Weights (Horizon-Aware)"):
                            if weights_by_bucket:
                                st.json(weights_by_bucket)
                            else:
                                st.info("Weights not available (insufficient history or backtest not run).")
                    else:
                        st.warning("Could not extract ensemble forecast data for visualization")

                # Store in session (new schema)
                st.session_state.trained_models[f"{selected_store}_{selected_product}"] = {
                    "final_report": final_report,
                    "forecast": forecast,
                    "backtest": backtest,
                    "timestamp": datetime.now(),
                    "config": {"store": selected_store, "product": selected_product, "days": forecast_days},
                }

            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")
                st.code(traceback.format_exc())

    # Show history
    if st.session_state.get("trained_models"):
        st.markdown("---")
        st.markdown("### Analysis History")

        for model_key, model_data in st.session_state.trained_models.items():
            timestamp = model_data["timestamp"].strftime("%Y-%m-%d %H:%M")
            with st.expander(f"{model_key} - {timestamp}"):
                st.markdown("**Final Report (Preview)**")
                preview = (model_data.get("final_report", "") or "")[:300]
                st.text(preview + ("..." if len(preview) >= 300 else ""))
