"""
数据库访问模块
负责从PostgreSQL数据库加载逐笔委托和成交数据
"""
from typing import List, Tuple, Optional
import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor
from datetime import datetime, date
import logging

logger = logging.getLogger(__name__)


class DatabaseConnection:
    """数据库连接管理器"""
    
    def __init__(self, host: str, port: int, database: str, 
                 user: str, password: str, 
                 min_conn: int = 1, max_conn: int = 5):
        """
        初始化数据库连接池
        
        Args:
            host: 数据库主机地址
            port: 数据库端口
            database: 数据库名称
            user: 用户名
            password: 密码
            min_conn: 最小连接数
            max_conn: 最大连接数
        """
        self.config = {
            'host': host,
            'port': port,
            'database': database,
            'user': user,
            'password': password
        }
        
        try:
            self.pool = psycopg2.pool.ThreadedConnectionPool(
                min_conn, max_conn,
                **self.config
            )
            logger.info(f"Database connection pool created successfully: {host}:{port}/{database}")
        except Exception as e:
            logger.error(f"Failed to create database connection pool: {e}")
            raise
    
    def get_connection(self):
        """从连接池获取连接"""
        try:
            conn = self.pool.getconn()
            return conn
        except Exception as e:
            logger.error(f"Failed to get connection from pool: {e}")
            raise
    
    def return_connection(self, conn):
        """归还连接到连接池"""
        if conn:
            self.pool.putconn(conn)
    
    def close_all(self):
        """关闭所有连接"""
        if self.pool:
            self.pool.closeall()
            logger.info("All database connections closed")
    
    def __enter__(self):
        """支持上下文管理器"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出时关闭所有连接"""
        self.close_all()


class DataLoader:
    """数据加载器"""
    
    def __init__(self, db_connection: DatabaseConnection):
        """
        初始化数据加载器
        
        Args:
            db_connection: 数据库连接管理器
        """
        self.db_connection = db_connection
        self.logger = logging.getLogger(__name__)
    
    def load_order_ticks(self, symbol: str, trade_date: date,
                         start_time: Optional[str] = None,
                         end_time: Optional[str] = None) -> List[Tuple]:
        """
        加载逐笔委托数据
        
        Args:
            symbol: 股票代码
            trade_date: 交易日期
            start_time: 开始时间（格式：HH:MM:SS）
            end_time: 结束时间（格式：HH:MM:SS）
        
        Returns:
            逐笔委托记录列表，每条记录为元组:
            (SecurityID, TradeDate, OrderTime, LocalTimeStamp, OrderType, 
             Side, Price, Volume, MainSeq, SubSeq, OrderNO)
        """
        conn = self.db_connection.get_connection()
        
        try:
            cursor = conn.cursor()
            
            # 构建SQL查询
            sql = """
                SELECT "SecurityID",
                       "TradeDate",
                       "OrderTime",
                       "LocalTimeStamp",
                       "OrderType",
                       "Side",
                       "Price",
                       "Volume",
                       "MainSeq",
                       "SubSeq",
                       "OrderNO"
                FROM "order"
                WHERE "TradeDate"::date = %s
                    AND "SecurityID" = %s
                    AND "OrderTime" >= ("TradeDate" + interval '9 hours 00 minutes')
            """
            params = [trade_date, symbol]
            
            # 添加时间范围过滤
            if start_time:
                sql += " AND \"OrderTime\" >= (\"TradeDate\" + interval %s)"
                params.append(start_time)
            
            if end_time:
                sql += " AND \"OrderTime\" <= (\"TradeDate\" + interval %s)"
                params.append(end_time)
            
            sql += " ORDER BY \"OrderTime\" ASC, \"SubSeq\" ASC"
            
            self.logger.debug(f"Executing order query: symbol={symbol}, date={trade_date}")
            cursor.execute(sql, params)
            
            rows = cursor.fetchall()
            cursor.close()
            
            self.logger.info(f"Loaded {len(rows)} order ticks for {symbol} on {trade_date}")
            return rows
            
        except Exception as e:
            self.logger.error(f"Failed to load order ticks: {e}")
            raise
        finally:
            self.db_connection.return_connection(conn)
    
    def load_trans_ticks(self, symbol: str, trade_date: date,
                         start_time: Optional[str] = None,
                         end_time: Optional[str] = None) -> List[Tuple]:
        """
        加载逐笔成交数据
        
        Args:
            symbol: 股票代码
            trade_date: 交易日期
            start_time: 开始时间（格式：HH:MM:SS）
            end_time: 结束时间（格式：HH:MM:SS）
        
        Returns:
            逐笔成交记录列表，每条记录为元组:
            (SecurityID, TradeDate, TradeTime, LocalTimeStamp, ExecType,
             TradePrice, TradeVolume, MainSeq, SubSeq, BuyNo, SellNo)
        """
        conn = self.db_connection.get_connection()
        
        try:
            cursor = conn.cursor()
            
            # 构建SQL查询
            sql = """
                SELECT "SecurityID",
                       "TradeDate",
                       "TradeTime",
                       "LocalTimeStamp",
                       "ExecType",
                       "TradePrice",
                       "TradeVolume",
                       "MainSeq",
                       "SubSeq",
                       "BuyNo",
                       "SellNo"
                FROM "trans"
                WHERE "TradeDate"::date = %s
                    AND "SecurityID" = %s
                    AND "TradeTime" >= ("TradeDate" + interval '9 hours 00 minutes')
            """
            params = [trade_date, symbol]
            
            # 添加时间范围过滤
            if start_time:
                sql += " AND \"TradeTime\" >= (\"TradeDate\" + interval %s)"
                params.append(start_time)
            
            if end_time:
                sql += " AND \"TradeTime\" <= (\"TradeDate\" + interval %s)"
                params.append(end_time)
            
            sql += " ORDER BY \"TradeTime\" ASC, \"SubSeq\" ASC"
            
            self.logger.debug(f"Executing trans query: symbol={symbol}, date={trade_date}")
            cursor.execute(sql, params)
            
            rows = cursor.fetchall()
            cursor.close()
            
            self.logger.info(f"Loaded {len(rows)} trans ticks for {symbol} on {trade_date}")
            return rows
            
        except Exception as e:
            self.logger.error(f"Failed to load trans ticks: {e}")
            raise
        finally:
            self.db_connection.return_connection(conn)
    
    def merge_ticks(self, order_ticks: List[Tuple], 
                    trans_ticks: List[Tuple]) -> List[Tuple[str, Tuple]]:
        """
        合并委托和成交数据，按时间戳排序
        
        Args:
            order_ticks: 委托数据列表
            trans_ticks: 成交数据列表
        
        Returns:
            合并后的数据列表，每条记录为 (tick_type, row)
            tick_type 为 'order' 或 'trans'
        """
        # 标记数据类型
        order_with_type = [('order', row) for row in order_ticks]
        trans_with_type = [('trans', row) for row in trans_ticks]
        
        # 合并并排序
        # order的时间戳在索引2，trans的时间戳也在索引2
        # 相同时间戳时，order优先
        def get_sort_key(item):
            tick_type, row = item
            timestamp = row[2]  # OrderTime 或 TradeTime
            type_priority = 0 if tick_type == 'order' else 1
            return (timestamp, type_priority)
        
        all_ticks = sorted(order_with_type + trans_with_type, key=get_sort_key)
        
        self.logger.info(f"Merged {len(all_ticks)} ticks (order: {len(order_ticks)}, trans: {len(trans_ticks)})")
        return all_ticks
    
    def test_connection(self) -> bool:
        """
        测试数据库连接
        
        Returns:
            连接是否成功
        """
        try:
            conn = self.db_connection.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.close()
            self.db_connection.return_connection(conn)
            self.logger.info("Database connection test successful")
            return True
        except Exception as e:
            self.logger.error(f"Database connection test failed: {e}")
            return False
