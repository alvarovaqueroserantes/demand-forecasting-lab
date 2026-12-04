import pandas as pd
import logging
from prophet import Prophet
from typing import Dict, Any
from forecasting.types import ForecastResult

class ForecastEngine:
    def __init__(self):
        self.model = None

    def fit(self, df: pd.DataFrame) -> Dict[str, Any]:
        if 'ds' not in df.columns or 'y' not in df.columns:
            raise ValueError("Prophet requires 'ds' and 'y' columns.")
        self.model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        self.model.fit(df)
        return {"model": "prophet"}

    def predict(self, periods: int = 30) -> ForecastResult:
        if self.model is None:
            raise ValueError("Call fit() first.")
        future = self.model.make_future_dataframe(periods=periods)
        forecast = self.model.predict(future).tail(periods)

        dates = pd.to_datetime(forecast['ds']).dt.strftime("%Y-%m-%d").tolist()
        yhat = forecast['yhat'].astype(float).tolist()
        lower = forecast['yhat_lower'].astype(float).tolist()
        upper = forecast['yhat_upper'].astype(float).tolist()

        return ForecastResult(
            model_name="prophet",
            dates=dates,
            yhat=yhat,
            yhat_lower=lower,
            yhat_upper=upper
        )

    def prepare_data(self, df: pd.DataFrame, date_col: str, value_col: str) -> pd.DataFrame:
        data = df[[date_col, value_col]].rename(columns={date_col: 'ds', value_col: 'y'}).copy()
        data['ds'] = pd.to_datetime(data['ds'])
        return data
