import pandas as pd
import numpy as np
import json
import os
import logging
from datetime import datetime, timedelta
from typing import List, Tuple, Union, Dict

# Configure logging to show up when imported
logger = logging.getLogger(__name__)

class DataValidator:
    """
    Module 01: Data Validation
    Handles schema validation, gap detection, value integrity, and outlier detection.
    """
    def __init__(self, config_source: Union[str, Dict]):
        self.config = self._resolve_config(config_source)
        
        # Adjust paths to be relative to where the script is run, or absolute
        self.base_path = self.config['project']['base_path']
        self.input_dir = os.path.join(self.base_path, self.config['data']['input_path'])
        self.output_dir = os.path.join(self.base_path, self.config['data']['output_path'])
        self.req_cols = self.config['validation']['schema']['required_columns']
        
        os.makedirs(self.output_dir, exist_ok=True)

    def _resolve_config(self, source: Union[str, Dict]) -> dict:
        if isinstance(source, dict):
            return source
        elif isinstance(source, str):
            with open(source, 'r') as f:
                return json.load(f)
        else:
            raise TypeError("Config must be path or dict")

    def _log_data_issue(self, df: pd.DataFrame, context: str, level: str = "WARNING"):
        if not df.empty:
            msg = f"\n   >>> [DATA INSPECTION] {context}:\n{df.to_string()}\n   " + "-"*40
            if level == "WARNING":
                logger.warning(msg)
            else:
                logger.info(msg)

    def load_data(self, file_name: str) -> pd.DataFrame:
        file_path = os.path.join(self.input_dir, file_name)
        if not os.path.exists(file_path):
             raise FileNotFoundError(f"Input file not found: {file_path}")
        return pd.read_csv(file_path)

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        missing_cols = [col for col in self.req_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Schema Check FAILED. Missing: {missing_cols}")
            return False, missing_cols
        return True, []

    def validate_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        time_col = self.req_cols[0]
        try:
            df[time_col] = pd.to_datetime(df[time_col])
            df = df.sort_values(by=time_col).reset_index(drop=True)
            return df
        except Exception as e:
            logger.error(f"Timestamp parsing FAILED: {e}")
            raise

    def check_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        time_col = self.req_cols[0]
        min_tolerance = self.config['validation']['thresholds']['gap_tolerance_minutes']
        time_shift = self.config['validation']['thresholds'].get('gap_logic_time_shift_hours', 0)
        known_halts = self.config['validation']['thresholds'].get('known_halt_times', [])
        
        virtual_time = df[time_col] + timedelta(hours=time_shift)
        time_diff = df[time_col].diff()
        is_same_virtual_day = virtual_time.dt.date == virtual_time.shift(1).dt.date
        is_large_gap = time_diff > timedelta(minutes=min_tolerance)
        gap_mask = is_large_gap & is_same_virtual_day
        
        if gap_mask.any() and known_halts:
            indices_to_ignore = []
            for idx in df[gap_mask].index:
                gap_start_time = df.loc[idx - 1, time_col].strftime("%H:%M")
                if gap_start_time in known_halts:
                    indices_to_ignore.append(idx)
            if indices_to_ignore:
                gap_mask.loc[indices_to_ignore] = False

        gaps = df[gap_mask].copy()
        if not gaps.empty:
            gaps['gap_size'] = time_diff[gap_mask]
            self._log_data_issue(gaps, f"Detected INTRADAY Missing Data (> {min_tolerance}m)")
        return gaps

    def check_value_integrity(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        checks = self.config['validation']['checks']
        price_cols = [c for c in self.req_cols if c.lower() in ['open', 'high', 'low', 'close']]
        zeros = pd.DataFrame()
        negatives = pd.DataFrame()

        if not checks['allow_zero_prices']:
            mask = (df[price_cols] == 0).any(axis=1)
            zeros = df[mask]
            if not zeros.empty:
                self._log_data_issue(zeros, "Detected Zero Values")

        if not checks['allow_negative_prices']:
            mask = (df[price_cols] < 0).any(axis=1)
            negatives = df[mask]
            if not negatives.empty:
                self._log_data_issue(negatives, "Detected Negative Values")
        return zeros, negatives

    def check_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.config['validation']['checks']['enforce_price_consistency']:
            return pd.DataFrame()
        mask_h_l = df['high'] < df['low']
        mask_l_oc = (df['low'] > df['open']) | (df['low'] > df['close'])
        inconsistent = df[mask_h_l | mask_l_oc]
        if not inconsistent.empty:
            self._log_data_issue(inconsistent, "Detected Inconsistent OHLC Rows")
        return inconsistent

    def check_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        threshold = self.config['validation']['thresholds']['outlier_threshold_pct']
        pct_change = df['close'].pct_change().abs()
        mask = pct_change > threshold
        outliers = df[mask].copy()
        if not outliers.empty:
            outliers['pct_change'] = pct_change[mask]
            self._log_data_issue(outliers, f"Detected Outliers (> {threshold:.0%})")
        return outliers

    def run(self):
        files = self.config['data']['files']
        results = []
        logger.info(f"{'='*30} STARTING DATA VALIDATION {'='*30}")
        
        for file_name in files:
            logger.info(f"Processing: {file_name}")
            try:
                df = self.load_data(file_name)
                
                valid_schema, missing = self.validate_schema(df)
                if not valid_schema:
                    msg = f"Skipped (Missing columns: {missing})"
                    logger.error(msg)
                    results.append((file_name, "FAILED", msg))
                    continue 
                
                df = self.validate_timestamps(df)
                self.check_gaps(df)
                self.check_value_integrity(df)
                self.check_consistency(df)
                self.check_outliers(df)
                
                output_path = os.path.join(self.output_dir, file_name)
                df.to_csv(output_path, index=False)
                results.append((file_name, "SUCCESS", output_path))
                
            except Exception as e:
                logger.error(f"Critical error processing {file_name}: {e}")
                results.append((file_name, "ERROR", str(e)))

        logger.info(f"{'='*30} VALIDATION SUMMARY {'='*30}")
        for file_name, status, info in results:
            logger.info(f"{file_name:<20} | {status:<10} | {info}")