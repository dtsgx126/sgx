import logging

# 从 enums.py 中导入枚举类型
try:
    # 尝试从 l2data_reader 导入
    from l2data_reader.enums import (
        OrdActionType, Direction, TrdType
    )
except ImportError:
    # 如果失败，从本地导入
    from .enums import (
        OrdActionType, Direction, TrdType
    )

# 配置日志
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.hasHandlers():
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)


class Order:
    def __init__(self, seq_no, order_id, symbol, price, volume, side):
        """
        订单对象
        
        参数:
          seq_no: 订单序列号
          order_id: 订单ID
          symbol: 标的名称，如 "BTCUSDT"
          price: 委托价格
          volume: 委托数量
          side: 订单方向，取值为枚举 Direction.BUY 或 Direction.SELL
        """
        self.seq_no = seq_no
        self.order_id = order_id
        self.symbol = symbol
        self.price = price
        self.volume = volume
        self.side = side

    def __repr__(self):
        return (f"Order(seq={self.seq_no}, order_id={self.order_id}, symbol={self.symbol}, "
                f"side={self.side}, price={self.price}, vol={self.volume})")


class OrderBook:
    def __init__(self, symbol, snapshot_depth=-1):
        """
        初始化订单簿
        
        参数:
          symbol: 标的名称
          snapshot_depth: 快照返回的档位数量，默认为 -1
        """
        self.symbol = symbol
        self.snapshot_depth = snapshot_depth
        self.buy_levels = {}   # 买盘：键为价格，值为累计挂单量（降序显示）
        self.sell_levels = {}  # 卖盘：键为价格，值为累计挂单量（升序显示）
        self.order_map = {}    # 订单映射：order_id -> Order
        self.trade_date = 0
        self.transact_time = 0
        self.last_price = 0.0
        self.upper_limit_price = 9999999999.0
        self.lower_limit_price = 0.0
        
        # 时间戳追踪：订单簿当前状态的时间戳（datetime对象）
        self.current_time = None
        
        # 记录订单事件流（保持订单簿当前状态的所有事件）
        self.order_events = []  # 存储 {event_type, timestamp, side, order_id, price, volume}

    def _get_snapshot(self, depth=None):
        """
        内部方法：获取当前订单簿快照（不更新 last_snapshot）
        """
        if depth is None:
            depth = self.snapshot_depth
        # 买盘快照：按价格降序排序
        bids = sorted(self.buy_levels.items(), key=lambda x: x[0], reverse=True)
        bids = bids[:depth] if depth > 0 else bids        
        bid_prices = [price for price, volume in bids]
        bid_volumes = [volume for price, volume in bids]

        # 卖盘快照：按价格升序排序
        asks = sorted(self.sell_levels.items(), key=lambda x: x[0])
        asks = asks[:depth] if depth > 0 else asks        
        ask_prices = [price for price, volume in asks]
        ask_volumes = [volume for price, volume in asks]

        snapshot_data = {
            "symbol": str(self.symbol),
            "bid_price": bid_prices,
            "bid_volume": bid_volumes,
            "ask_price": ask_prices,
            "ask_volume": ask_volumes,
            "trade_date": self.trade_date,
            "transact_time": self.transact_time,
            "last_price": self.last_price,
            "upper_limit_price": self.upper_limit_price,
            "lower_limit_price": self.lower_limit_price,
        }
        return snapshot_data


    
    def update_by_tick(self, ticks):
        """
        更新涨跌停价格
        """
        for tick in ticks:
            try:
                self.upper_limit_price = tick.get("upper_limit_price")
                self.lower_limit_price = tick.get("lower_limit_price")
            except Exception as e:
                logger.error(f"更新涨跌停价格时出错: {e}")

    def add_order(self, order):
        """
        添加订单，并将订单挂单数量聚合到订单簿中，同时记录在订单映射中
        """
        if order.side == Direction.BUY:
            self.buy_levels[order.price] = self.buy_levels.get(order.price, 0) + order.volume
            logger.debug(f"添加买单: {order}, 当前该价位聚合量: {self.buy_levels[order.price]}")
        elif order.side == Direction.SELL:
            self.sell_levels[order.price] = self.sell_levels.get(order.price, 0) + order.volume
            logger.debug(f"添加卖单: {order}, 当前该价位聚合量: {self.sell_levels[order.price]}")
        else:
            logger.warning(f"未知订单方向: {order.side}")
        self.order_map[order.order_id] = order
        
        # 记录添加事件
        if self.current_time:  # 确保有时间戳
            self.order_events.append({
                'event_type': 'add',
                'timestamp': self.current_time,
                'side': 'sell' if order.side == Direction.SELL else 'buy',
                'order_id': order.order_id,
                'price': order.price,
                'volume': order.volume
            })

    def cancel_order(self, order):
        """
        根据撤单订单对象，从订单簿中扣减相应挂单数量，并在订单映射中删除该订单
        """
        if order.side == Direction.BUY:
            if order.price in self.buy_levels:
                self.buy_levels[order.price] -= order.volume
                logger.debug(f"撤销买单: {order}, 撤单后该价位剩余量: {self.buy_levels.get(order.price, 0)}")
                if self.buy_levels[order.price] <= 0:
                    del self.buy_levels[order.price]
            else:
                logger.warning(f"撤单失败，买盘无此价格: {order.price}")
        elif order.side == Direction.SELL:
            if order.price in self.sell_levels:
                self.sell_levels[order.price] -= order.volume
                logger.debug(f"撤销卖单: {order}, 撤单后该价位剩余量: {self.sell_levels.get(order.price, 0)}")
                if self.sell_levels[order.price] <= 0:
                    del self.sell_levels[order.price]
            else:
                logger.warning(f"撤单失败，卖盘无此价格: {order.price}")
        if order.order_id in self.order_map:
            del self.order_map[order.order_id]
            
            # 记录撤单事件
            if self.current_time:
                self.order_events.append({
                    'event_type': 'cancel',
                    'timestamp': self.current_time,
                    'side': 'sell' if order.side == Direction.SELL else 'buy',
                    'order_id': order.order_id,
                    'price': order.price,
                    'volume': order.volume
                })
        else:
            logger.warning(f"订单映射中未找到订单: {order.order_id}")

    def reduce_order(self, order_id, volume, trade):
        """
        根据订单号从订单簿中扣减挂单数量（部分或全部）
        
        参数:
          order_id: 订单号
          volume: 扣减数量
          trade: 成交信息（保留参数兼容性）
          
        返回实际扣减的数量
        """
        order = self.order_map.get(order_id)
        if order is None:
            logger.warning(f"订单 {order_id} 在订单映射中未找到")
            return 0
        reduce_qty = min(order.volume, volume)
        if order.side == Direction.BUY:
            if order.price in self.buy_levels:
                self.buy_levels[order.price] -= reduce_qty
                if self.buy_levels[order.price] <= 0:
                    del self.buy_levels[order.price]
            else:
                logger.warning(f"买盘价位 {order.price} 不存在于订单簿中")
        elif order.side == Direction.SELL:
            if order.price in self.sell_levels:
                self.sell_levels[order.price] -= reduce_qty
                if self.sell_levels[order.price] <= 0:
                    del self.sell_levels[order.price]
            else:
                logger.warning(f"卖盘价位 {order.price} 不存在于订单簿中")
        
        order.volume -= reduce_qty
        if order.volume <= 0:
            del self.order_map[order_id]
        logger.debug(f"订单 {order_id} 扣减数量 {reduce_qty}")
        return reduce_qty

    def update_by_entrusts(self, entrusts):
        """
        根据逐笔委托列表更新订单簿。
        每个委托字典必须包含以下字段：
          - order_type: 枚举值，取值为 OrdActionType.ADD 或 OrdActionType.DELETE
          - order_side: 枚举值，取值为 Direction.BUY 或 Direction.SELL（或采用 "side" 字符串表示 Buy/Sell）
          - seq_no, symbol, price, volume
          
        当 order_type 为 OrdActionType.ADD 时，新增订单，
        当 order_type 为 OrdActionType.DELETE 时，根据 seq_no 扣减挂单数量（支持部分撤单）。
        """
        for entrust in entrusts:
            order_type = entrust.get("order_type")
            seq_no = entrust.get("seq_no")
            order_id = entrust.get("order_id")
            symbol = entrust.get("symbol")
            price = entrust.get("price")
            volume = entrust.get("volume")
            order_side = entrust.get("order_side")
            if order_type == OrdActionType.ADD:
                order = Order(seq_no, order_id, symbol, price, volume, order_side)
                self.add_order(order)
            elif order_type == OrdActionType.DELETE:
                # 使用订单映射进行部分或全部撤单操作
                if order_id in self.order_map:
                    self.reduce_order(order_id, volume, entrust)
                else:
                    logger.debug(f"订单映射: {self.order_map}")
                    logger.warning(f"委托撤单: 序号 {order_id} 的订单不存在")
            elif order_type == OrdActionType.STATUS:
                logger.debug(f"产品状态订单: {entrust}")
            else:
                logger.warning(f"未知的 order_type: {order_type} 在委托 {entrust}")
                continue
            self.trade_date = entrust.get('trade_date', 0)
            self.transact_time = entrust.get('transact_time', 0)

    def process_trade(self, trade):
        """
        根据逐笔成交报文更新订单簿，报文要求包含以下字段：
          - trade_type: 枚举值，可能取值为 TrdType.UNKNOWN, TrdType.UNKNOWN_N, TrdType.BUY, TrdType.SELL
          - volume: 成交数量
          - buy_order_no 和/或 sell_order_no: 对应订单号
          
        处理规则：
          - 若 trade_type 为 TrdType.UNKNOWN（委托撤单），报文仅包含买方或卖方订单号，
            则仅对该侧进行扣减处理。
          - 若 trade_type 为 TrdType.UNKNOWN_N、TrdType.BUY 或 TrdType.SELL，
            则报文同时包含 buy_order_no 与 sell_order_no，对两侧订单分别进行扣减处理。
        
        返回字典，记录原始 trade 及各订单扣减情况。
        """
        deductions = []
        ttype = trade.get("trade_type")
        trade_volume = trade.get("volume", 0)
        if ttype == TrdType.UNKNOWN:
            if trade.get("buy_order_no") is not None:
                order_id = trade.get("buy_order_no")
                deducted = self.reduce_order(order_id, trade_volume, trade)
                deductions.append({"order_id": order_id, "side": "Buy", "deducted": deducted})
            if trade.get("sell_order_no") is not None:
                order_id = trade.get("sell_order_no")
                deducted = self.reduce_order(order_id, trade_volume, trade)
                deductions.append({"order_id": order_id, "side": "Sell", "deducted": deducted})
        elif ttype in [TrdType.UNKNOWN_N, TrdType.BUY, TrdType.SELL]:
            buy_order_no = trade.get("buy_order_no")
            sell_order_no = trade.get("sell_order_no")
            if buy_order_no is not None and sell_order_no is not None:
                deducted_buy = self.reduce_order(buy_order_no, trade_volume,trade)
                deductions.append({"order_id": buy_order_no, "side": "Buy", "deducted": deducted_buy})
                deducted_sell = self.reduce_order(sell_order_no, trade_volume,trade)
                deductions.append({"order_id": sell_order_no, "side": "Sell", "deducted": deducted_sell})
                self.last_price = trade.get("trade_price", 0)
                
                # 记录成交事件（包含买卖双方订单号）
                if deducted_buy > 0 and deducted_sell > 0 and self.current_time:
                    self.order_events.append({
                        'event_type': 'trade',
                        'timestamp': self.current_time,
                        'buy_order_id': buy_order_no,
                        'sell_order_id': sell_order_no,
                        'trade_price': trade.get("trade_price", 0),
                        'trade_volume': trade_volume
                    })
            else:
                logger.warning(f"成交报文要求同时包含买方与卖方订单号: {trade}")
        else:
            logger.warning(f"未知的成交类型: {ttype}")
        return {"trade": trade, "deductions": deductions}

    def update_by_trades(self, trades):
        """
        根据逐笔成交列表更新订单簿，报文格式要求每个成交包含：
          - trade_type, volume, buy_order_no, sell_order_no
        返回每笔成交的扣减记录列表。
        """
        results = []
        for trade in trades:
            result = self.process_trade(trade)
            self.trade_date = trade.get('trade_date', 0)
            self.transact_time = trade.get('transact_time', 0)
            results.append(result)
        return results

    def update_from_tick(self, tick_type, row):
        """
        从数据库tick数据更新订单簿
        
        参数:
          tick_type: 'order' 或 'trans'
          row: 数据库查询返回的元组
        """
        # 清空上一个tick的事件记录，只保留当前tick的事件
        self.order_events.clear()
        
        if tick_type == 'order':
            # 解析order表字段
            security_id = row[0]
            trade_date = row[1]
            order_time = row[2]  # datetime对象
            local_timestamp = row[3]
            order_type = row[4]
            side = row[5]
            price = row[6]
            volume = row[7]
            main_seq = row[8]
            sub_seq = row[9]
            order_no = row[10]
            
            # 更新时间戳
            if order_time is not None:
                self.current_time = order_time
            else:
                logger.error(f"OrderTime为None，订单号: {order_no}")
            
            # 处理限价委托
            if order_type == 2:
                # 映射Side到Direction枚举
                order_side = Direction.BUY if side == 1 else Direction.SELL
                order = Order(sub_seq, order_no, security_id, price, volume, order_side)
                self.add_order(order)
            # 处理撤单委托
            elif order_type == 0:
                if order_no in self.order_map:
                    order_obj = self.order_map[order_no]
                    self.cancel_order(order_obj)
                else:
                    logger.debug(f"撤单时订单 {order_no} 不存在")
            else:
                logger.debug(f"忽略OrderType={order_type}的委托")
                
        elif tick_type == 'trans':
            # 解析trans表字段
            security_id = row[0]
            trade_date = row[1]
            trade_time = row[2]  # datetime对象
            local_timestamp = row[3]
            exec_type = row[4]
            trade_price = row[5]
            trade_volume = row[6]
            main_seq = row[7]
            sub_seq = row[8]
            buy_no = row[9]
            sell_no = row[10]
            
            self.current_time = trade_time
            # 处理撤单
            if exec_type == '2' or trade_price == 0:
                if buy_no and buy_no != 0:
                    self.reduce_order(buy_no, trade_volume, None)
                    self.order_events.append({
                        'event_type': 'cancel',
                        'timestamp': self.current_time,
                        'side': 'buy',
                        'buy_order_id': buy_no,
                        'cancel_volume': trade_volume
                    })
                if sell_no and sell_no != 0:
                    self.reduce_order(sell_no, trade_volume, None)
                    self.order_events.append({
                        'event_type': 'cancel',
                        'timestamp': self.current_time,
                        'side': 'sell',
                        'buy_order_id': sell_no,
                        'cancel_volume': trade_volume
                    })
                
            # 处理成交
            elif exec_type == '1' and trade_price > 0:
                if buy_no and buy_no != 0 and sell_no and sell_no != 0:
                    reduced_buy = self.reduce_order(buy_no, trade_volume, None)
                    reduced_sell = self.reduce_order(sell_no, trade_volume, None)
                    if reduced_buy > 0 and reduced_sell > 0:
                        self.last_price = trade_price
                        # 记录成交事件

                        self.order_events.append({
                            'event_type': 'trade',
                            'timestamp': self.current_time,
                            'buy_order_id': buy_no,
                            'sell_order_id': sell_no,
                            'trade_price': trade_price,
                            'trade_volume': trade_volume
                        })
                else:
                    logger.warning(f"成交数据缺少买卖订单号: BuyNo={buy_no}, SellNo={sell_no}")
            else:
                logger.warning(f"未知的ExecType: {exec_type}, TradePrice: {trade_price}")
        else:
            logger.error(f"未知的tick_type: {tick_type}")
    
    def get_snapshot(self, depth=None):
        """
        获取订单簿快照（适配训练流程）
        
        参数:
          depth: 档位数量，默认使用初始化时的snapshot_depth
          
        返回:
          包含timestamp、is_valid等字段的快照字典
        """
        if depth is None:
            depth = self.snapshot_depth
        
        # 买盘快照：按价格降序排序
        bids = sorted(self.buy_levels.items(), key=lambda x: x[0], reverse=True)
        bids = bids[:depth] if depth > 0 else bids
        bid_prices = [price for price, volume in bids]
        bid_volumes = [volume for price, volume in bids]
        
        # 卖盘快照：按价格升序排序
        asks = sorted(self.sell_levels.items(), key=lambda x: x[0])
        asks = asks[:depth] if depth > 0 else asks
        ask_prices = [price for price, volume in asks]
        ask_volumes = [volume for price, volume in asks]
        
        
        snapshot = {
            'symbol': str(self.symbol),
            'timestamp': self.current_time,  # datetime对象或None
            'bid_prices': bid_prices,
            'bid_volumes': bid_volumes,
            'ask_prices': ask_prices,
            'ask_volumes': ask_volumes,
            'last_price': self.last_price,
            'total_orders': len(self.order_map),
            'order_events': list(self.order_events)  # 返回事件列表的副本，避免引用问题
        }
        
        return snapshot
    

    
    def __repr__(self):
        return (f"OrderBook(symbol={self.symbol}, "
                f"buy_levels={self.buy_levels}, sell_levels={self.sell_levels})")


class SnapshotManager:
    """
    快照管理器：用于收集和管理订单簿快照
    """
    
    def __init__(self):
        """
        初始化快照管理器
        """
        self.snapshots = []
    
    def add_snapshot(self, snapshot):
        """
        添加快照到列表
        
        参数:
          snapshot: 订单簿快照字典
        """
        self.snapshots.append(snapshot)
    
    def __len__(self):
        """
        返回快照数量
        """
        return len(self.snapshots)
