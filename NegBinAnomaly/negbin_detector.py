"""
负二项分布时间序列异常检测模块
适用于过离散计数时序数据，如订单量、访问次数、错误计数等
"""
import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, List, Dict, Optional, Any
import json
import pickle


class NegBinDetector:
    """
    基于负二项分布的时间序列异常检测器
    
    负二项分布适用于计数数据的异常检测，尤其是方差大于均值的过离散数据。
    相比泊松分布，负二项分布能更好地拟合实际的计数时序数据（如订单量、访问次数）。
    """
    
    def __init__(self, window_size: int = 50, threshold_percentile: float = 0.01):
        """
        初始化负二项分布异常检测器
        
        参数:
            window_size: int, 滑动窗口大小，用于拟合负二项分布
            threshold_percentile: float, 异常阈值（百分位数），
                               低于此概率的点被标记为异常，默认0.01（1%）
        """
        self.window_size = window_size
        self.threshold_percentile = threshold_percentile
        self.n = None  # 负二项分布的成功次数参数
        self.p = None  # 负二项分布的成功概率参数
        self.mean = None  # 分布均值
        self.var = None  # 分布方差
        self.threshold_low = None  # 下界阈值
        self.threshold_high = None  # 上界阈值
        self.is_fitted = False
        
    def fit(self, data: np.ndarray) -> 'NegBinDetector':
        """
        训练模型：拟合负二项分布参数
        
        参数:
            data: np.ndarray, 训练数据（一维非负整数数组）
            
        返回:
            self: 训练后的检测器对象
        """
        # 验证数据
        if not isinstance(data, np.ndarray):
            data = np.array(data)
        
        if data.ndim != 1:
            raise ValueError("训练数据必须是一维数组")
            
        if np.any(data < 0):
            raise ValueError("负二项分布要求数据非负")
            
        if not np.all(np.equal(np.mod(data, 1), 0)):
            raise ValueError("负二项分布要求数据为整数（计数数据）")
            
        if len(data) < self.window_size:
            raise ValueError(f"训练数据长度 ({len(data)}) 必须大于等于窗口大小 ({self.window_size})")
        
        # 计算均值和方差
        self.mean = np.mean(data)
        self.var = np.var(data, ddof=1)
        
        # 检查过离散性
        if self.var <= self.mean:
            raise ValueError(
                f"数据方差 ({self.var:.2f}) 应大于均值 ({self.mean:.2f}) 才适合使用负二项分布。"
                f"如果方差≈均值，请考虑使用泊松分布。"
            )
        
        # 使用矩估计法估计负二项分布参数
        # E(X) = μ = n(1-p)/p
        # Var(X) = σ² = n(1-p)/p²
        # 从这两个方程可以推导出：
        # p = μ / σ²
        # n = μ² / (σ² - μ)
        
        self.p = self.mean / self.var
        self.n = (self.mean ** 2) / (self.var - self.mean)
        
        # 确保参数在有效范围内
        self.p = np.clip(self.p, 1e-10, 1 - 1e-10)
        self.n = max(self.n, 0.1)
        
        # 计算异常阈值（基于累积分布函数）
        self.threshold_low = stats.nbinom.ppf(self.threshold_percentile, self.n, self.p)
        self.threshold_high = stats.nbinom.ppf(1 - self.threshold_percentile, self.n, self.p)
        
        self.is_fitted = True
        
        return self
    
    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        预测异常：返回异常标签（1=异常，0=正常）
        
        参数:
            data: np.ndarray, 待检测数据（一维非负整数数组）
            
        返回:
            np.ndarray: 异常标签数组（1=异常，0=正常）
        """
        if not self.is_fitted:
            raise RuntimeError("模型未训练，请先调用 fit() 方法")
        
        if not isinstance(data, np.ndarray):
            data = np.array(data)
            
        if data.ndim != 1:
            raise ValueError("待检测数据必须是一维数组")
        
        # 计算每个点的累积概率
        cdf_values = stats.nbinom.cdf(data, self.n, self.p)
        
        # 标记异常：累积概率低于阈值百分位数或高于(1-阈值百分位数)
        anomalies = (cdf_values < self.threshold_percentile) | (cdf_values > (1 - self.threshold_percentile))
        
        return anomalies.astype(int)
    
    def score(self, data: np.ndarray) -> np.ndarray:
        """
        计算异常分数：返回每个点的异常程度（概率质量函数值的负对数）
        
        参数:
            data: np.ndarray, 待检测数据（一维非负整数数组）
            
        返回:
            np.ndarray: 异常分数数组（负对数似然，值越大越异常）
        """
        if not self.is_fitted:
            raise RuntimeError("模型未训练，请先调用 fit() 方法")
        
        if not isinstance(data, np.ndarray):
            data = np.array(data)
            
        if data.ndim != 1:
            raise ValueError("待检测数据必须是一维数组")
        
        # 计算概率质量函数（PMF）
        pmf_values = stats.nbinom.pmf(data, self.n, self.p)
        
        # 使用负对数似然作为异常分数（避免log(0)）
        scores = -np.log(pmf_values + 1e-10)
        
        return scores
    
    def detect_with_details(self, data: np.ndarray) -> Dict[str, Any]:
        """
        检测异常并返回详细信息
        
        参数:
            data: np.ndarray, 待检测数据（一维非负整数数组）
            
        返回:
            dict: 包含异常标签、分数、统计信息等的字典
        """
        if not self.is_fitted:
            raise RuntimeError("模型未训练，请先调用 fit() 方法")
        
        predictions = self.predict(data)
        scores = self.score(data)
        cdf_values = stats.nbinom.cdf(data, self.n, self.p)
        
        anomaly_indices = np.where(predictions == 1)[0].tolist()
        
        result = {
            "total_points": len(data),
            "anomaly_count": int(np.sum(predictions)),
            "anomaly_rate": float(np.mean(predictions)),
            "anomaly_indices": anomaly_indices,
            "predictions": predictions.tolist(),
            "scores": scores.tolist(),
            "cdf_values": cdf_values.tolist(),
            "model_params": {
                "n": float(self.n),
                "p": float(self.p),
                "mean": float(self.mean),
                "variance": float(self.var),
                "dispersion_ratio": float(self.var / self.mean),  # 离散度比率
                "threshold_low": float(self.threshold_low),
                "threshold_high": float(self.threshold_high),
                "threshold_percentile": float(self.threshold_percentile)
            }
        }
        
        return result
    
    def save(self, filepath: str) -> None:
        """
        保存模型到文件
        
        参数:
            filepath: str, 保存路径
        """
        if not self.is_fitted:
            raise RuntimeError("模型未训练，无法保存")
        
        model_data = {
            "window_size": self.window_size,
            "threshold_percentile": self.threshold_percentile,
            "n": self.n,
            "p": self.p,
            "mean": self.mean,
            "var": self.var,
            "threshold_low": self.threshold_low,
            "threshold_high": self.threshold_high,
            "is_fitted": self.is_fitted
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'NegBinDetector':
        """
        从文件加载模型
        
        参数:
            filepath: str, 模型文件路径
            
        返回:
            NegBinDetector: 加载的检测器对象
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        detector = cls(
            window_size=model_data["window_size"],
            threshold_percentile=model_data["threshold_percentile"]
        )
        detector.n = model_data["n"]
        detector.p = model_data["p"]
        detector.mean = model_data["mean"]
        detector.var = model_data["var"]
        detector.threshold_low = model_data["threshold_low"]
        detector.threshold_high = model_data["threshold_high"]
        detector.is_fitted = model_data["is_fitted"]
        
        return detector


class DataLoader:
    """数据加载器：支持CSV和TXT格式，自动转换数据格式"""
    
    @staticmethod
    def is_log_format(df: pd.DataFrame) -> bool:
        """
        检测是否为日志格式数据
        
        参数:
            df: pd.DataFrame, 输入数据框
            
        返回:
            bool: 是否为日志格式
        """
        # 检测常见的日志列
        log_indicators = ['eventid', 'event', 'log', 'level', 'component', 'content', 'message']
        columns_lower = [col.lower() for col in df.columns]
        
        # 如果有2个以上的日志特征列，认为是日志格式
        matches = sum(1 for indicator in log_indicators if any(indicator in col for col in columns_lower))
        return matches >= 2
    
    @staticmethod
    def convert_log_to_timeseries(df: pd.DataFrame, time_window: str = '1min') -> pd.DataFrame:
        """
        将日志数据转换为时序计数数据
        
        参数:
            df: pd.DataFrame, 日志数据
            time_window: str, 时间窗口（如 '1min', '5min', '1H'）
            
        返回:
            pd.DataFrame: 包含time和value列的时序数据
        """
        # 查找时间相关的列
        time_cols = []
        date_col = None
        time_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'date' in col_lower and date_col is None:
                date_col = col
            elif 'time' in col_lower and 'timestamp' not in col_lower and time_col is None:
                time_col = col
            elif 'timestamp' in col_lower:
                time_cols.append(col)
        
        # 构造时间戳
        if time_cols:
            # 已有timestamp列
            timestamp_col = time_cols[0]
            try:
                timestamps = pd.to_datetime(df[timestamp_col])
            except:
                # 如果转换失败，使用组合方式
                timestamps = None
        else:
            timestamps = None
        
        # 如果没有现成的timestamp，尝试组合Date和Time列
        if timestamps is None and date_col and time_col:
            try:
                # 组合日期和时间
                df['datetime_temp'] = df[date_col].astype(str) + ' ' + df[time_col].astype(str)
                timestamps = pd.to_datetime(df['datetime_temp'], format='%y%m%d %H%M%S', errors='coerce')
                df.drop('datetime_temp', axis=1, inplace=True)
            except:
                timestamps = None
        
        if timestamps is None:
            # 如果还是没有时间戳，生成序列号
            timestamps = pd.Series(range(len(df)), name='time')
            time_window = None  # 不进行时间聚合
        
        # 按时间窗口聚合计数
        if time_window:
            # 创建带时间戳的数据框
            temp_df = pd.DataFrame({'timestamp': timestamps, 'count': 1})
            temp_df = temp_df.dropna(subset=['timestamp'])
            
            # 按时间窗口重采样
            temp_df.set_index('timestamp', inplace=True)
            result_df = temp_df.resample(time_window).sum().reset_index()
            result_df.columns = ['time', 'value']
        else:
            # 简单计数（每行为1个事件）
            result_df = pd.DataFrame({
                'time': range(len(df)),
                'value': 1
            })
            # 按时间窗口滚动求和
            window_size = 10  # 每10行统计一次
            result_df['value'] = result_df['value'].rolling(window=window_size, min_periods=1).sum().astype(int)
        
        return result_df
    
    @staticmethod
    def detect_and_convert_format(df: pd.DataFrame, 
                                   auto_convert: bool = True,
                                   value_column: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        检测数据格式并自动转换为标准格式（time和value列）
        
        参数:
            df: pd.DataFrame, 输入数据框
            auto_convert: bool, 是否自动转换格式，默认True
            value_column: Optional[str], 用户指定的数值列名，如果为None则自动检测
            
        返回:
            tuple: (转换后的数据框, 转换信息字典)
        """
        conversion_info = {
            "converted": False,
            "original_columns": list(df.columns),
            "message": "",
            "time_column": None,
            "value_column": None,
            "conversion_type": None
        }
        
        # 情况1: 已经有标准的time和value列
        has_time = "time" in df.columns
        has_value = "value" in df.columns
        
        if has_time and has_value:
            conversion_info["message"] = "✓ 数据集已包含标准的'time'和'value'列，无需转换"
            conversion_info["time_column"] = "time"
            conversion_info["value_column"] = "value"
            conversion_info["conversion_type"] = "standard"
            return df, conversion_info
        
        # 情况2: 用户指定了value列名
        if value_column and value_column in df.columns:
            if not auto_convert:
                raise ValueError(f"数据集缺少标准的'time'和'value'列，但auto_convert=False")
            
            new_df = pd.DataFrame()
            
            # 查找可能的时间列
            time_col = None
            for col in df.columns:
                if col.lower() in ['time', 'timestamp', 'date', 'datetime', '时间', '日期']:
                    time_col = col
                    break
            
            if time_col:
                new_df['time'] = df[time_col]
            else:
                # 生成序列号作为时间索引
                new_df['time'] = range(len(df))
            
            new_df['value'] = df[value_column].astype(int)
            
            conversion_info["converted"] = True
            conversion_info["message"] = f"⚠️ 已将列'{value_column}'转换为'value'列"
            if time_col:
                conversion_info["message"] += f"，列'{time_col}'转换为'time'列"
            else:
                conversion_info["message"] += f"，生成序列号作为'time'列"
            conversion_info["time_column"] = time_col or "序列号"
            conversion_info["value_column"] = value_column
            conversion_info["conversion_type"] = "user_specified"
            
            return new_df, conversion_info
        
        # 情况3: 自动检测并转换
        if not auto_convert:
            raise ValueError(
                f"数据集缺少标准的'time'和'value'列。\n"
                f"当前列: {list(df.columns)}\n"
                f"请设置auto_convert=True以自动转换格式"
            )
        
        new_df = pd.DataFrame()
        
        # 3.1 查找时间列
        time_col = None
        time_candidates = []
        for col in df.columns:
            col_lower = str(col).lower()
            if any(keyword in col_lower for keyword in ['time', 'timestamp', 'date', 'datetime', '时间', '日期']):
                time_candidates.append(col)
        
        if time_candidates:
            time_col = time_candidates[0]
            new_df['time'] = df[time_col]
        else:
            # 尝试检测日期格式列（但排除纯数值列）
            for col in df.columns:
                # 跳过数值类型的列（避免将整数误认为时间戳）
                if pd.api.types.is_numeric_dtype(df[col]):
                    continue
                try:
                    pd.to_datetime(df[col].head(10))
                    time_col = col
                    new_df['time'] = df[col]
                    break
                except:
                    continue
        
        if time_col is None:
            # 生成序列号作为时间索引
            new_df['time'] = range(len(df))
        
        # 3.2 查找数值列
        value_col = None
        value_candidates = []
        
        # 首先查找列名中包含value/count/num等关键词的列
        for col in df.columns:
            if col == time_col:
                continue
            col_lower = str(col).lower()
            # 检查列名是否包含关键词
            keywords = ['value', 'count', 'num', 'amount', 'quantity', '数值', '计数', '数量']
            if any(keyword in col_lower for keyword in keywords):
                # 验证该列确实是数值类型
                try:
                    pd.to_numeric(df[col], errors='raise')
                    value_candidates.append(col)
                except (ValueError, TypeError):
                    continue
        
        # 然后查找数值类型的列
        for col in df.columns:
            if col == time_col:
                continue
            if col not in value_candidates:
                try:
                    # 尝试转换为数值类型
                    pd.to_numeric(df[col], errors='raise')
                    if pd.api.types.is_numeric_dtype(df[col]):
                        value_candidates.append(col)
                except (ValueError, TypeError):
                    continue
        
        if value_candidates:
            value_col = value_candidates[0]
        else:
            # 如果没有明显的数值列，选择第一个可转换为数值的非时间列
            for col in df.columns:
                if col != time_col:
                    try:
                        pd.to_numeric(df[col], errors='raise')
                        value_col = col
                        break
                    except (ValueError, TypeError):
                        continue
        
        if value_col is None:
            raise ValueError("无法找到合适的数值列进行转换")
        
        try:
            new_df['value'] = df[value_col].astype(int)
        except (ValueError, TypeError):
            # 如果无法转换为整数，尝试先转换为浮点数再取整
            new_df['value'] = df[value_col].astype(float).astype(int)
        
        conversion_info["converted"] = True
        conversion_info["message"] = (
            f"⚠️ 数据格式已自动转换:\n"
            f"  - '{value_col}' → 'value' 列\n"
            f"  - '{time_col or '序列号'}' → 'time' 列\n"
            f"  原始列: {list(df.columns)}"
        )
        conversion_info["time_column"] = time_col or "序列号"
        conversion_info["value_column"] = value_col
        conversion_info["conversion_type"] = "auto_detected"
        
        return new_df, conversion_info
    
    @staticmethod
    def load_csv(filepath: str, value_column: str = "value", 
                 timestamp_column: Optional[str] = None, 
                 nrows: Optional[int] = None,
                 auto_convert: bool = True,
                 time_window: str = '1min') -> Tuple[np.ndarray, Optional[pd.Series], Dict[str, Any]]:
        """
        从CSV文件加载时间序列数据，支持自动格式转换和日志数据处理
        
        参数:
            filepath: str, CSV文件路径
            value_column: str, 数值列名，默认"value"
            timestamp_column: Optional[str], 时间戳列名，如果为None则自动检测
            nrows: Optional[int], 加载的行数限制
            auto_convert: bool, 是否自动转换数据格式，默认True
            time_window: str, 日志数据的时间聚合窗口（如 '1min', '5min', '1H'）
            
        返回:
            tuple: (数据数组, 时间戳序列或None, 转换信息字典)
        """
        df = pd.read_csv(filepath, nrows=nrows)
        
        # 检测是否为日志格式
        is_log = DataLoader.is_log_format(df)
        
        if is_log:
            # 日志格式：转换为时序计数数据
            if not auto_convert:
                raise ValueError(
                    f"检测到日志格式数据，但auto_convert=False。\n"
                    f"日志数据必须转换为时序计数格式。请设置auto_convert=True"
                )
            
            print("\n" + "="*60)
            print("📋 检测到日志格式数据")
            print("="*60)
            print(f"正在将日志转换为时序计数数据...")
            print(f"时间窗口: {time_window}")
            print("="*60 + "\n")
            
            df = DataLoader.convert_log_to_timeseries(df, time_window=time_window)
            
            conversion_info = {
                "converted": True,
                "message": f"✓ 日志数据已转换为时序计数格式（时间窗口: {time_window}）",
                "conversion_type": "log_to_timeseries",
                "time_window": time_window
            }
            
            print("\n" + "="*60)
            print("📊 日志转换完成")
            print("="*60)
            print(conversion_info["message"])
            print(f"生成数据点数: {len(df)}")
            print("="*60 + "\n")
            
        elif "value" not in df.columns or ("time" not in df.columns and timestamp_column is None):
            # 需要转换格式
            df, conversion_info = DataLoader.detect_and_convert_format(
                df, 
                auto_convert=auto_convert,
                value_column=value_column if value_column != "value" else None
            )
            
            # 打印转换信息
            if conversion_info["converted"]:
                print("\n" + "="*60)
                print("📊 数据格式转换通知")
                print("="*60)
                print(conversion_info["message"])
                print("="*60 + "\n")
        else:
            conversion_info = {
                "converted": False,
                "message": "数据格式符合要求，无需转换",
                "conversion_type": "standard"
            }
        
        # 提取数据
        data = df["value"].values.astype(int)
        
        timestamps = None
        if "time" in df.columns:
            try:
                timestamps = pd.to_datetime(df["time"])
            except:
                # 如果无法转换为时间戳，保留原样
                timestamps = df["time"]
        elif timestamp_column and timestamp_column in df.columns:
            timestamps = pd.to_datetime(df[timestamp_column])
        
        return data, timestamps, conversion_info
    
    @staticmethod
    def load_txt(filepath: str, delimiter: str = ' ', 
                 nrows: Optional[int] = None) -> np.ndarray:
        """
        从TXT文件加载时间序列数据
        
        参数:
            filepath: str, TXT文件路径
            delimiter: str, 分隔符，默认空格
            nrows: Optional[int], 加载的行数限制
            
        返回:
            np.ndarray: 数据数组（一维整数）
        """
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if nrows and i >= nrows:
                    break
                line = line.strip()
                if line:
                    values = [int(float(x)) for x in line.split(delimiter) if x]
                    data.extend(values)
        
        return np.array(data, dtype=int)
    
    @staticmethod
    def save_csv(filepath: str, data: np.ndarray, 
                 predictions: Optional[np.ndarray] = None,
                 scores: Optional[np.ndarray] = None,
                 timestamps: Optional[pd.Series] = None) -> None:
        """
        保存检测结果到CSV文件
        
        参数:
            filepath: str, 保存路径
            data: np.ndarray, 原始数据
            predictions: Optional[np.ndarray], 异常预测（0/1）
            scores: Optional[np.ndarray], 异常分数
            timestamps: Optional[pd.Series], 时间戳
        """
        result_df = pd.DataFrame({"value": data})
        
        if timestamps is not None:
            result_df.insert(0, "timestamp", timestamps)
        
        if predictions is not None:
            result_df["is_anomaly"] = predictions
        
        if scores is not None:
            result_df["anomaly_score"] = scores
        
        result_df.to_csv(filepath, index=False)

