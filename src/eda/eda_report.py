"""
EDA Report Generator
====================
Generates comprehensive exploratory data analysis reports
for retail stock forecasting datasets.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

from .stock_analyzer import StockAnalyzer, StockPatternAnalysis
from .anomaly_detector import AnomalyDetector, ReplenishmentDetector
from .trend_decomposer import TrendDecomposer

logger = logging.getLogger(__name__)


class EDAReportGenerator:
    """
    Generates comprehensive EDA reports for retail stock data.
    
    Provides:
    - Executive summary
    - Per-product analysis
    - Risk assessment
    - Data quality report
    - Recommendations
    """
    
    def __init__(self, language: str = 'en'):
        """
        Args:
            language: Report language ('en' or 'es')
        """
        self.language = language
        self.stock_analyzer = StockAnalyzer()
        self.anomaly_detector = AnomalyDetector()
        self.replenishment_detector = ReplenishmentDetector()
        self.trend_decomposer = TrendDecomposer()
    
    def generate_full_report(self,
                            df: pd.DataFrame,
                            product_col: str = 'product_id',
                            stock_col: str = 'stock_level',
                            date_col: str = 'date') -> Dict[str, Any]:
        """
        Generate comprehensive EDA report.
        
        Args:
            df: Long-format DataFrame with stock data
            product_col: Column name for product identifier
            stock_col: Column name for stock levels
            date_col: Column name for dates
            
        Returns:
            Dictionary with complete EDA results
        """
        report = {
            'generated_at': datetime.now().isoformat(),
            'language': self.language,
            'dataset_overview': {},
            'product_analyses': {},
            'risk_assessment': {},
            'data_quality': {},
            'recommendations': [],
            'executive_summary': ''
        }
        
        # Dataset overview
        report['dataset_overview'] = self._generate_overview(df, product_col, stock_col, date_col)
        
        # Per-product analysis
        products = df[product_col].unique()
        for product_id in products:
            product_df = df[df[product_col] == product_id].sort_values(date_col)
            report['product_analyses'][str(product_id)] = self._analyze_product(
                product_df, str(product_id), stock_col, date_col
            )
        
        # Risk assessment
        report['risk_assessment'] = self._generate_risk_assessment(report['product_analyses'])
        
        # Data quality
        report['data_quality'] = self._assess_data_quality(df, product_col, stock_col, date_col)
        
        # Recommendations
        report['recommendations'] = self._generate_recommendations(report)
        
        # Executive summary
        report['executive_summary'] = self._generate_executive_summary(report)
        
        return report
    
    def _generate_overview(self,
                          df: pd.DataFrame,
                          product_col: str,
                          stock_col: str,
                          date_col: str) -> Dict[str, Any]:
        """Generate dataset overview statistics."""
        return {
            'n_products': int(df[product_col].nunique()),
            'n_records': len(df),
            'date_range': {
                'start': str(df[date_col].min()),
                'end': str(df[date_col].max()),
                'n_periods': int(df[date_col].nunique())
            },
            'stock_statistics': {
                'total_current_stock': float(df.groupby(product_col)[stock_col].last().sum()),
                'avg_stock_per_product': float(df[stock_col].mean()),
                'min_stock': float(df[stock_col].min()),
                'max_stock': float(df[stock_col].max())
            }
        }
    
    def _analyze_product(self,
                        product_df: pd.DataFrame,
                        product_id: str,
                        stock_col: str,
                        date_col: str) -> Dict[str, Any]:
        """Analyze a single product."""
        stock_series = product_df[stock_col]
        dates = product_df[date_col]
        
        # Stock pattern analysis
        pattern_analysis = self.stock_analyzer.analyze_product(
            stock_series, product_id, dates
        )
        
        # Replenishment detection
        replenishments = self.replenishment_detector.detect(stock_series, dates)
        replenishment_pattern = self.replenishment_detector.get_replenishment_pattern(replenishments)
        
        # Anomaly detection
        anomalies = self.anomaly_detector.detect(stock_series, dates)
        anomaly_summary = self.anomaly_detector.get_anomaly_summary(anomalies)
        
        # Trend decomposition
        decomposition = self.trend_decomposer.decompose(stock_series)
        
        return {
            'pattern_analysis': {
                'current_stock': pattern_analysis.current_stock,
                'weeks_of_stock': pattern_analysis.weeks_of_stock,
                'avg_weekly_consumption': pattern_analysis.avg_weekly_consumption,
                'consumption_volatility': pattern_analysis.consumption_volatility,
                'trend_direction': pattern_analysis.trend_direction,
                'trend_strength': pattern_analysis.trend_r_squared,
                'velocity_class': pattern_analysis.velocity_class,
                'pattern_type': pattern_analysis.pattern_type,
                'health_score': pattern_analysis.health_score,
                'risk_level': pattern_analysis.risk_level,
                'stockout_probability_4w': pattern_analysis.stockout_probability_4w
            },
            'replenishment': {
                'count': replenishment_pattern['count'],
                'avg_quantity': replenishment_pattern['avg_quantity'],
                'avg_cycle_weeks': replenishment_pattern['avg_cycle'],
                'regularity': replenishment_pattern['regularity'],
                'next_expected_period': replenishment_pattern['next_expected_period'],
                'events': [
                    {
                        'period': e.period_index,
                        'date': e.date,
                        'quantity': e.quantity_added,
                        'confidence': e.confidence
                    }
                    for e in replenishments
                ]
            },
            'anomalies': {
                'total_count': anomaly_summary['total_count'],
                'by_type': anomaly_summary['by_type'],
                'by_severity': anomaly_summary['by_severity'],
                'critical_periods': anomaly_summary['critical_periods']
            },
            'decomposition': {
                'trend_direction': decomposition.trend_direction,
                'trend_strength': decomposition.trend_strength,
                'seasonal_strength': decomposition.seasonal_strength,
                'dominant_period': decomposition.dominant_period,
                'noise_ratio': decomposition.noise_ratio
            }
        }
    
    def _generate_risk_assessment(self, 
                                  product_analyses: Dict[str, Dict]) -> Dict[str, Any]:
        """Generate overall risk assessment."""
        critical_products = []
        high_risk_products = []
        stockout_risks = []
        
        for product_id, analysis in product_analyses.items():
            pattern = analysis['pattern_analysis']
            
            if pattern['risk_level'] == 'critical':
                critical_products.append({
                    'product_id': product_id,
                    'weeks_of_stock': pattern['weeks_of_stock'],
                    'health_score': pattern['health_score']
                })
            elif pattern['risk_level'] == 'high':
                high_risk_products.append({
                    'product_id': product_id,
                    'weeks_of_stock': pattern['weeks_of_stock'],
                    'health_score': pattern['health_score']
                })
            
            if pattern['stockout_probability_4w'] > 0.3:
                stockout_risks.append({
                    'product_id': product_id,
                    'probability': pattern['stockout_probability_4w'],
                    'weeks_of_stock': pattern['weeks_of_stock']
                })
        
        # Sort by risk
        critical_products.sort(key=lambda x: x['health_score'])
        high_risk_products.sort(key=lambda x: x['health_score'])
        stockout_risks.sort(key=lambda x: -x['probability'])
        
        return {
            'critical_products': critical_products,
            'high_risk_products': high_risk_products,
            'stockout_risks': stockout_risks[:5],  # Top 5
            'overall_risk_level': 'critical' if critical_products else ('high' if high_risk_products else 'normal')
        }
    
    def _assess_data_quality(self,
                            df: pd.DataFrame,
                            product_col: str,
                            stock_col: str,
                            date_col: str) -> Dict[str, Any]:
        """Assess overall data quality."""
        issues = []
        
        # Missing values
        missing_stock = df[stock_col].isna().sum()
        if missing_stock > 0:
            issues.append({
                'type': 'missing_values',
                'severity': 'high' if missing_stock > len(df) * 0.05 else 'medium',
                'count': int(missing_stock),
                'description': f'{missing_stock} missing stock values'
            })
        
        # Negative values
        negative_stock = (df[stock_col] < 0).sum()
        if negative_stock > 0:
            issues.append({
                'type': 'negative_values',
                'severity': 'high',
                'count': int(negative_stock),
                'description': f'{negative_stock} negative stock values'
            })
        
        # Duplicate records
        duplicates = df.duplicated(subset=[product_col, date_col]).sum()
        if duplicates > 0:
            issues.append({
                'type': 'duplicates',
                'severity': 'medium',
                'count': int(duplicates),
                'description': f'{duplicates} duplicate records'
            })
        
        # Data gaps
        for product_id in df[product_col].unique():
            product_df = df[df[product_col] == product_id].sort_values(date_col)
            dates = pd.to_datetime(product_df[date_col])
            if len(dates) > 1:
                gaps = dates.diff().dropna()
                median_gap = gaps.median()
                large_gaps = (gaps > median_gap * 2).sum()
                if large_gaps > 0:
                    issues.append({
                        'type': 'data_gaps',
                        'severity': 'low',
                        'product_id': str(product_id),
                        'count': int(large_gaps),
                        'description': f'{large_gaps} data gaps for {product_id}'
                    })
        
        # Calculate quality score
        total_issues = sum(1 for i in issues if i['severity'] == 'high') * 3 + \
                      sum(1 for i in issues if i['severity'] == 'medium') * 2 + \
                      sum(1 for i in issues if i['severity'] == 'low')
        
        quality_score = max(0, 100 - total_issues * 5)
        
        return {
            'quality_score': quality_score,
            'issues': issues,
            'completeness': float(1 - df[stock_col].isna().mean()),
            'consistency': float(1 - (negative_stock + duplicates) / len(df))
        }
    
    def _generate_recommendations(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate actionable recommendations."""
        recommendations = []
        
        # Critical stock recommendations
        risk = report['risk_assessment']
        for product in risk['critical_products']:
            recommendations.append({
                'priority': 'CRITICAL',
                'category': 'inventory',
                'product_id': product['product_id'],
                'action': f"URGENT: Reorder {product['product_id']} immediately",
                'reason': f"Only {product['weeks_of_stock']:.1f} weeks of stock remaining",
                'impact': 'Prevent stockout'
            })
        
        # High risk recommendations
        for product in risk['high_risk_products'][:3]:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'inventory',
                'product_id': product['product_id'],
                'action': f"Plan reorder for {product['product_id']}",
                'reason': f"Stock running low ({product['weeks_of_stock']:.1f} weeks)",
                'impact': 'Maintain service level'
            })
        
        # Data quality recommendations
        quality = report['data_quality']
        if quality['quality_score'] < 80:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'data_quality',
                'action': 'Review and clean data quality issues',
                'reason': f"Data quality score: {quality['quality_score']}/100",
                'impact': 'Improve forecast accuracy'
            })
        
        # Forecasting recommendations
        for product_id, analysis in report['product_analyses'].items():
            pattern = analysis['pattern_analysis']
            
            if pattern['consumption_volatility'] > 0.5:
                recommendations.append({
                    'priority': 'MEDIUM',
                    'category': 'forecasting',
                    'product_id': product_id,
                    'action': f"Use robust forecasting for {product_id}",
                    'reason': f"High demand volatility ({pattern['consumption_volatility']:.2f})",
                    'impact': 'Better uncertainty estimation'
                })
        
        # Sort by priority
        priority_order = {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 4))
        
        return recommendations
    
    def _generate_executive_summary(self, report: Dict[str, Any]) -> str:
        """Generate executive summary text."""
        overview = report['dataset_overview']
        risk = report['risk_assessment']
        quality = report['data_quality']
        
        if self.language == 'es':
            summary = f"""
## Resumen Ejecutivo

### Visión General del Dataset
- **Productos analizados:** {overview['n_products']}
- **Período:** {overview['date_range']['start']} a {overview['date_range']['end']}
- **Stock total actual:** {overview['stock_statistics']['total_current_stock']:,.0f} unidades

### Evaluación de Riesgo
- **Nivel de riesgo general:** {risk['overall_risk_level'].upper()}
- **Productos críticos:** {len(risk['critical_products'])}
- **Productos alto riesgo:** {len(risk['high_risk_products'])}
- **Productos con riesgo de stockout (4 semanas):** {len(risk['stockout_risks'])}

### Calidad de Datos
- **Puntuación de calidad:** {quality['quality_score']}/100
- **Completitud:** {quality['completeness']*100:.1f}%
- **Problemas detectados:** {len(quality['issues'])}

### Acciones Prioritarias
"""
        else:
            summary = f"""
## Executive Summary

### Dataset Overview
- **Products analyzed:** {overview['n_products']}
- **Period:** {overview['date_range']['start']} to {overview['date_range']['end']}
- **Total current stock:** {overview['stock_statistics']['total_current_stock']:,.0f} units

### Risk Assessment
- **Overall risk level:** {risk['overall_risk_level'].upper()}
- **Critical products:** {len(risk['critical_products'])}
- **High risk products:** {len(risk['high_risk_products'])}
- **Products with stockout risk (4 weeks):** {len(risk['stockout_risks'])}

### Data Quality
- **Quality score:** {quality['quality_score']}/100
- **Completeness:** {quality['completeness']*100:.1f}%
- **Issues detected:** {len(quality['issues'])}

### Priority Actions
"""
        
        # Add top recommendations
        for rec in report['recommendations'][:5]:
            summary += f"- [{rec['priority']}] {rec['action']}\n"
        
        return summary
    
    def to_markdown(self, report: Dict[str, Any]) -> str:
        """Convert report to markdown format."""
        md = report['executive_summary']
        
        md += "\n\n---\n\n"
        md += "## Detailed Product Analysis\n\n"
        
        for product_id, analysis in report['product_analyses'].items():
            pattern = analysis['pattern_analysis']
            md += f"### {product_id}\n\n"
            md += f"| Metric | Value |\n|--------|-------|\n"
            md += f"| Current Stock | {pattern['current_stock']:,.0f} |\n"
            md += f"| Weeks of Stock | {pattern['weeks_of_stock']:.1f} |\n"
            md += f"| Weekly Consumption | {pattern['avg_weekly_consumption']:,.0f} |\n"
            md += f"| Trend | {pattern['trend_direction']} |\n"
            md += f"| Velocity | {pattern['velocity_class']} |\n"
            md += f"| Health Score | {pattern['health_score']:.0f}/100 |\n"
            md += f"| Risk Level | {pattern['risk_level']} |\n\n"
        
        return md
