# pragma pylint: disable=unused-argument, unused-variable, protected-access, invalid-name

"""This module manage Telegram communication"""

import asyncio
import json
import logging
import re
from collections.abc import Callable, Coroutine
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial, wraps
from html import escape
from itertools import chain
from math import isnan
from threading import Thread
from typing import Any, Literal

from tabulate import tabulate
from telegram import (
    BotCommand,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    Update,
)
from telegram.constants import ChatAction, KeyboardButtonStyle, MessageLimit, ParseMode
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram.ext import Application, CallbackContext, CallbackQueryHandler, CommandHandler

from freqtrade.__init__ import __version__
from freqtrade.constants import DUST_PER_COIN, Config
from freqtrade.enums import MarketDirection, RPCMessageType, SignalDirection, TradingMode
from freqtrade.exceptions import OperationalException
from freqtrade.misc import chunks, plural
from freqtrade.persistence import Trade
from freqtrade.persistence.custom_data import _CustomData
from freqtrade.rpc import RPC, RPCException, RPCHandler
from freqtrade.rpc.rpc_types import (
    RPCEntryMsg,
    RPCExitMsg,
    RPCLiquidationWarningMsg,
    RPCOrderMsg,
    RPCSendMsg,
)
from freqtrade.util import (
    dt_from_ts,
    dt_humanize_delta,
    fmt_coin,
    fmt_coin2,
    format_date,
    format_pct,
    round_value,
)
from freqtrade.util.datetime_helpers import dt_now


MAX_MESSAGE_LENGTH = MessageLimit.MAX_TEXT_LENGTH


logger = logging.getLogger(__name__)

logger.debug("Included module rpc.telegram ...")


def safe_async_db(func: Callable[..., Any]):
    """
    Decorator to safely handle sessions when switching async context
    :param func: function to decorate
    :return: decorated function
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        """Decorator logic"""
        try:
            return func(*args, **kwargs)
        finally:
            Trade.session.remove()
            _CustomData.session.remove()

    return wrapper


def _kv(label: str, value: Any) -> str:
    """
    Format a "label: value" pair for telegram (HTML parse mode).
    The value is html-escaped.
    :param label: label, rendered bold
    :param value: value, rendered as code
    """
    return f"<b>{label}:</b> <code>{escape(str(value))}</code>"


@dataclass
class TimeunitMappings:
    header: str
    message: str
    message2: str
    callback: str
    default: int
    dateformat: str


def authorized_only(
    command_handler: Callable[..., Coroutine[Any, Any, None]] | None = None,
    *,
    show_typing: bool = False,
):
    """
    Decorator to check if the message comes from the correct chat_id
    can only be used with Telegram Class to decorate instance methods.
    Use as `@authorized_only` or `@authorized_only(show_typing=True)`.
    :param command_handler: Telegram CommandHandler
    :param show_typing: Show "typing..." in the chat while the handler runs.
        Only use for commands that can take a while.
    :return: decorated function
    """
    if command_handler is None:
        return partial(authorized_only, show_typing=show_typing)

    @wraps(command_handler)
    async def wrapper(self, *args, **kwargs) -> None:
        """Decorator logic"""
        update = kwargs.get("update") or args[0]

        # Reject unauthorized messages
        message: Message = (
            update.message if update.callback_query is None else update.callback_query.message
        )
        cchat_id: int = int(message.chat_id)
        ctopic_id: int | None = message.message_thread_id
        from_user_id: str = str(update.effective_user.id if update.effective_user else "")

        chat_id = int(self._config["telegram"]["chat_id"])
        if cchat_id != chat_id:
            logger.info(f"Rejected unauthorized message from: {cchat_id}")
            return None
        topic_id = self._config["telegram"].get("topic_id")
        if topic_id is not None and str(ctopic_id) != topic_id:
            # This can be quite common in multi-topic environments.
            logger.debug(f"Rejected message from wrong channel: {cchat_id}, {ctopic_id}")
            return None

        authorized = self._config["telegram"].get("authorized_users", None)
        if authorized is not None and from_user_id not in authorized:
            logger.info(f"Unauthorized user tried to control the bot: {from_user_id}")
            return None
        # Rollback session to avoid getting data stored in a transaction.
        Trade.rollback()
        _CustomData.session.rollback()
        logger.debug("Executing handler: %s for chat_id: %s", command_handler.__name__, chat_id)
        try:
            if show_typing:
                await self._send_typing()
            return await command_handler(self, *args, **kwargs)
        except RPCException as e:
            await self._send_msg(str(e), parse_mode=ParseMode.MARKDOWN)
        except BaseException:
            logger.exception("Exception occurred within Telegram module")
        finally:
            Trade.session.remove()
            _CustomData.session.remove()

    return wrapper


class Telegram(RPCHandler):
    """This class handles all telegram communication"""

    def __init__(self, rpc: RPC, config: Config) -> None:
        """
        Init the Telegram call, and init the super class RPCHandler
        :param rpc: instance of RPC Helper class
        :param config: Configuration object
        """
        super().__init__(rpc, config)

        self._app: Application
        self._loop: asyncio.AbstractEventLoop
        self._init_keyboard()
        self._start_thread()

    def _start_thread(self):
        """Creates and starts the polling thread"""
        self._thread = Thread(target=self._init, name="FTTelegram")
        self._thread.start()

    def _init_keyboard(self) -> None:
        """
        Validates the keyboard configuration from telegram config
        section.
        """
        self._keyboard: list[list[str | KeyboardButton]] = [
            ["/daily", "/profit", "/balance"],
            ["/status", "/status table", "/performance"],
            ["/count", "/start", "/stop", "/help"],
        ]
        # do not allow commands with mandatory arguments and critical cmds
        # TODO: DRY! - its not good to list all valid cmds here. But otherwise
        #       this needs refactoring of the whole telegram module (same
        #       problem in _help()).
        valid_keys: list[str] = [
            r"/start$",
            r"/pause$",
            r"/stop$",
            r"/status$",
            r"/status table$",
            r"/trades$",
            r"/performance$",
            r"/buys",
            r"/entries",
            r"/sells",
            r"/exits",
            r"/mix_tags",
            r"/daily$",
            r"/daily \d+$",
            r"/profit([_ ]long|[_ ]short)?$",
            r"/profit([_ ]long|[_ ]short)? \d+$",
            r"/stats$",
            r"/count$",
            r"/locks$",
            r"/balance$",
            r"/stopbuy$",
            r"/stopentry$",
            r"/reload_config$",
            r"/show_config$",
            r"/logs$",
            r"/whitelist$",
            r"/whitelist(\ssorted|\sbaseonly)+$",
            r"/blacklist$",
            r"/bl_delete$",
            r"/weekly$",
            r"/weekly \d+$",
            r"/monthly$",
            r"/monthly \d+$",
            r"/forcebuy$",
            r"/forcelong$",
            r"/forceshort$",
            r"/forcesell$",
            r"/forceexit$",
            r"/health$",
            r"/help$",
            r"/version$",
            r"/marketdir (long|short|even|none)$",
            r"/marketdir$",
        ]
        # Create keys for generation
        valid_keys_print = [k.replace("$", "") for k in valid_keys]

        # custom keyboard specified in config.json
        cust_keyboard = self._config["telegram"].get("keyboard", [])
        if cust_keyboard:
            combined = "(" + ")|(".join(valid_keys) + ")"
            # check for valid shortcuts
            invalid_keys = [
                b for b in chain.from_iterable(cust_keyboard) if not re.match(combined, b)
            ]
            if len(invalid_keys):
                err_msg = (
                    "config.telegram.keyboard: Invalid commands for "
                    f"custom Telegram keyboard: {invalid_keys}"
                    f"\nvalid commands are: {valid_keys_print}"
                )
                raise OperationalException(err_msg)
            else:
                self._keyboard = cust_keyboard
                logger.info(f"using custom keyboard from config.json: {self._keyboard}")

    def _init_telegram_app(self):
        return Application.builder().token(self._config["telegram"]["token"]).build()

    def _init(self) -> None:
        """
        Initializes this module with the given config
        and starts polling for message updates
        Runs in a separate thread.
        """
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

        self._app = self._init_telegram_app()

        self._loop.run_until_complete(self._startup_telegram())

    async def _setup_commands(self) -> None:
        """
        Registers all known command and callback handlers
        and publishes the commands for telegram's command menu ("/" autocomplete).
        """
        force_entry = self._config.get("force_entry_enable", False)
        futures = self._rpc._freqtrade.trading_mode != TradingMode.SPOT
        can_short = futures and self._rpc._freqtrade.strategy.can_short
        # (commands, handler, description for the telegram command menu)
        # The first command is shown in the menu, others are aliases.
        # Commands without description are not shown in the menu.
        commands: list[tuple[list[str], Callable, str | None]] = [
            (["status"], self._status, "Show open trades - optionally as table"),
            (["profit"], self._profit, "Show cumulative profit"),
            (["profit_long"], self._profit_long, "Show cumulative profit of long trades"),
            (["profit_short"], self._profit_short, "Show cumulative profit of short trades"),
            (["balance"], self._balance, "Show bot managed balance per currency"),
            (["start"], self._start, "Start the trader"),
            (["stop"], self._stop, "Stop the trader"),
            (["pause", "stopbuy", "stopentry"], self._pause, "Pause new entries"),
            (["forceexit", "forcesell", "fx"], self._force_exit, "Exit a trade immediately"),
            (
                ["forcelong", "forcebuy"],
                partial(self._force_enter, order_side=SignalDirection.LONG),
                "Enter a long trade immediately" if force_entry else None,
            ),
            (
                ["forceshort"],
                partial(self._force_enter, order_side=SignalDirection.SHORT),
                "Enter a short trade immediately" if force_entry and can_short else None,
            ),
            (["reload_trade"], self._reload_trade_from_exchange, "Reload trade from exchange"),
            (["trades"], self._trades, "Show recently closed trades"),
            (["delete"], self._delete_trade, "Delete a trade from the database"),
            (["cancel_open_order", "coo"], self._cancel_open_order, "Cancel open order of a trade"),
            (["performance"], self._performance, "Show performance per pair"),
            (["entries", "buys"], self._enter_tag_performance, "Show entry tag performance"),
            (["exits", "sells"], self._exit_reason_performance, "Show exit reason performance"),
            (["mix_tags"], self._mix_tag_performance, "Show entry tag + exit reason performance"),
            (["stats"], self._stats, "Show wins / losses by exit reason and durations"),
            (["daily"], self._daily, "Show profit per day"),
            (["weekly"], self._weekly, "Show profit per week"),
            (["monthly"], self._monthly, "Show profit per month"),
            (["count"], self._count, "Show number of open trades"),
            (["locks"], self._locks, "Show locked pairs"),
            (["unlock", "delete_locks"], self._delete_locks, "Unlock a pair or lock id"),
            (["reload_config", "reload_conf"], self._reload_config, "Reload configuration"),
            (["show_config", "show_conf"], self._show_config, "Show running configuration"),
            (["whitelist"], self._whitelist, "Show current whitelist"),
            (["blacklist"], self._blacklist, "Show or extend the blacklist"),
            (["blacklist_delete", "bl_delete"], self._blacklist_delete, "Remove from blacklist"),
            (["logs"], self._logs, "Show latest logs"),
            (["health"], self._health, "Show latest process timestamp"),
            (["help"], self._help, "Show all commands"),
            (["version"], self._version, "Show version"),
            (["marketdir"], self._changemarketdir, "Show or set market direction"),
            (["order"], self._order, "Show orders of a trade"),
            (["list_custom_data"], self._list_custom_data, "Show custom data of a trade"),
            (["tg_info"], self._tg_info, "Show telegram configuration for this chat"),
        ]
        # Register command handlers - and build the command menu
        handles = [CommandHandler(names, handler) for names, handler, _ in commands]
        bot_commands = [
            BotCommand(names[0], description) for names, _, description in commands if description
        ]
        callbacks = [
            CallbackQueryHandler(self._status_table, pattern="update_status_table"),
            CallbackQueryHandler(self._daily, pattern="update_daily"),
            CallbackQueryHandler(self._weekly, pattern="update_weekly"),
            CallbackQueryHandler(self._monthly, pattern="update_monthly"),
            CallbackQueryHandler(self._profit_long, pattern="update_profit_long"),
            CallbackQueryHandler(self._profit_short, pattern="update_profit_short"),
            CallbackQueryHandler(self._profit, pattern=r"update_profit$"),
            CallbackQueryHandler(self._balance, pattern="update_balance"),
            CallbackQueryHandler(self._performance, pattern="update_performance"),
            CallbackQueryHandler(
                self._enter_tag_performance, pattern="update_enter_tag_performance"
            ),
            CallbackQueryHandler(
                self._exit_reason_performance, pattern="update_exit_reason_performance"
            ),
            CallbackQueryHandler(self._mix_tag_performance, pattern="update_mix_tag_performance"),
            CallbackQueryHandler(self._count, pattern="update_count"),
            CallbackQueryHandler(self._force_exit_inline, pattern=r"force_exit__\S+"),
            CallbackQueryHandler(self._force_enter_inline, pattern=r"force_enter__\S+"),
        ]
        for handle in handles:
            self._app.add_handler(handle)

        for callback in callbacks:
            self._app.add_handler(callback)

        logger.info(
            "rpc.telegram is listening for following commands: %s",
            [[x for x in sorted(h.commands)] for h in handles],
        )
        try:
            await self._app.bot.set_my_commands(bot_commands)
        except TelegramError as telegram_err:
            logger.warning(f"Could not set telegram commands: {telegram_err.message}")

    async def _startup_telegram(self) -> None:
        retries = 3
        attempt = 0
        while attempt < retries:
            try:
                await self._app.initialize()
                await self._app.start()
                break
            except Exception as ex:
                logger.error(
                    "Error starting Telegram bot (attempt %d/%d): %s", attempt + 1, retries, ex
                )
                attempt += 1
                if attempt == retries:
                    logger.warning("Telegram init failed.")
                    return
                await asyncio.sleep(2)
        await self._setup_commands()
        if self._app.updater:
            await self._app.updater.start_polling(
                bootstrap_retries=10,
                timeout=20,
                drop_pending_updates=True,
            )
            while True:
                await asyncio.sleep(10)
                if not self._app.updater.running:
                    break

    async def _send_typing(self) -> None:
        """Show "typing..." in the chat while a slow command is being processed"""
        try:
            await self._app.bot.send_chat_action(
                chat_id=self._config["telegram"]["chat_id"],
                action=ChatAction.TYPING,
                message_thread_id=self._config["telegram"].get("topic_id"),
            )
        except TelegramError as telegram_err:
            logger.debug("Could not send chat action: %s", telegram_err.message)

    async def _cleanup_telegram(self) -> None:
        if self._app.updater:
            await self._app.updater.stop()
        await self._app.stop()
        await self._app.shutdown()

    def cleanup(self) -> None:
        """Stops all running telegram threads."""
        # This can take up to `timeout` from the call to `start_polling`.
        asyncio.run_coroutine_threadsafe(self._cleanup_telegram(), self._loop)
        self._thread.join()

    def _exchange_from_msg(self, msg: RPCOrderMsg | RPCLiquidationWarningMsg) -> str:
        """
        Extracts the exchange name from the given message.
        :param msg: The message to extract the exchange name from.
        :return: The exchange name.
        """
        return f"{msg['exchange']}{' (dry)' if self._config['dry_run'] else ''}"

    def _add_analyzed_candle(self, pair: str) -> str:
        candle_val = (
            self._config["telegram"].get("notification_settings", {}).get("show_candle", "off")
        )
        if candle_val != "off" and candle_val == "ohlc":
            analyzed_df, _ = self._rpc._freqtrade.dataprovider.get_analyzed_dataframe(
                pair, self._config["timeframe"]
            )
            candle = analyzed_df.iloc[-1].squeeze() if len(analyzed_df) > 0 else None
            if candle is not None:
                return (
                    f"<b>Candle OHLC</b>: <code>{candle['open']}, {candle['high']}, "
                    f"{candle['low']}, {candle['close']}</code>\n"
                )

        return ""

    def _format_entry_msg(self, msg: RPCEntryMsg) -> str:
        is_fill = msg["type"] in [RPCMessageType.ENTRY_FILL]
        emoji = "\N{CHECK MARK}" if is_fill else "\N{LARGE BLUE CIRCLE}"

        terminology = {
            "1_enter": "New Trade",
            "1_entered": "New Trade filled",
            "x_enter": "Increasing position",
            "x_entered": "Position increase filled",
        }

        key = f"{'x' if msg['sub_trade'] else '1'}_{'entered' if is_fill else 'enter'}"
        wording = terminology[key]

        message = (
            f"{emoji} <b>{self._exchange_from_msg(msg)}:</b>"
            f" {wording} (#{msg['trade_id']})\n"
            f"{_kv('Pair', msg['pair'])}\n"
        )
        message += self._add_analyzed_candle(msg["pair"])
        message += f"{_kv('Enter Tag', msg['enter_tag'])}\n" if msg.get("enter_tag") else ""
        message += f"{_kv('Amount', round_value(msg['amount'], 8))}\n"
        direction = msg["direction"]
        if msg.get("leverage") and msg.get("leverage", 1.0) != 1.0:
            direction += f" ({msg['leverage']:.3g}x)"
        message += f"{_kv('Direction', direction)}\n"
        message += f"{_kv('Open Rate', fmt_coin2(msg['open_rate'], msg['quote_currency']))}\n"
        if msg["type"] == RPCMessageType.ENTRY and msg["current_rate"]:
            current_rate = fmt_coin2(msg["current_rate"], msg["quote_currency"])
            message += f"{_kv('Current Rate', current_rate)}\n"

        profit_fiat_extra = self.__format_profit_fiat(msg, "stake_amount")  # type: ignore
        total = fmt_coin(msg["stake_amount"], msg["quote_currency"])

        message += _kv(f"{'New ' if msg['sub_trade'] else ''}Total", f"{total}{profit_fiat_extra}")

        return message

    def _format_exit_msg(self, msg: RPCExitMsg) -> str:
        duration = msg["close_date"].replace(microsecond=0) - msg["open_date"].replace(
            microsecond=0
        )
        duration_min = duration.total_seconds() / 60

        leverage_text = (
            f" ({msg['leverage']:.3g}x)"
            if msg.get("leverage") and msg.get("leverage", 1.0) != 1.0
            else ""
        )

        profit_fiat_extra = self.__format_profit_fiat(msg, "profit_amount")

        profit_extra = (
            f" ({msg['gain']}: {fmt_coin(msg['profit_amount'], msg['quote_currency'])}"
            f"{profit_fiat_extra})"
        )

        is_fill = msg["type"] == RPCMessageType.EXIT_FILL
        is_sub_trade = msg.get("sub_trade")
        is_sub_profit = msg["profit_amount"] != msg.get("cumulative_profit")
        is_final_exit = msg.get("is_final_exit", False) and is_sub_profit
        profit_prefix = "Sub " if is_sub_trade else ""
        cp_extra = ""
        exit_wording = "Exited" if is_fill else "Exiting"
        if is_sub_trade or is_final_exit:
            cp_fiat = self.__format_profit_fiat(msg, "cumulative_profit")

            if is_final_exit:
                profit_prefix = "Sub "
                cp_extra = (
                    _kv(
                        "Final Profit",
                        f"{format_pct(msg['final_profit_ratio'])} "
                        f"({fmt_coin(msg['cumulative_profit'], msg['stake_currency'])}{cp_fiat})",
                    )
                    + "\n"
                )
            else:
                exit_wording = f"Partially {exit_wording.lower()}"
                if msg["cumulative_profit"]:
                    cp_extra = (
                        _kv(
                            "Cumulative Profit",
                            f"{fmt_coin(msg['cumulative_profit'], msg['stake_currency'])}{cp_fiat}",
                        )
                        + "\n"
                    )
        enter_tag = f"{_kv('Enter Tag', msg['enter_tag'])}\n" if msg.get("enter_tag") else ""
        profit_label = f"{'' if is_fill else 'Unrealized '}{profit_prefix}Profit"
        message = (
            f"{self._get_exit_emoji(msg)} <b>{self._exchange_from_msg(msg)}:</b> "
            f"{exit_wording} {msg['pair']} (#{msg['trade_id']})\n"
            f"{self._add_analyzed_candle(msg['pair'])}"
            f"{_kv(profit_label, f'{format_pct(msg["profit_ratio"])}{profit_extra}')}\n"
            f"{cp_extra}"
            f"{enter_tag}"
            f"{_kv('Exit Reason', msg['exit_reason'])}\n"
            f"{_kv('Direction', msg['direction'] + leverage_text)}\n"
            f"{_kv('Amount', round_value(msg['amount'], 8))}\n"
            f"{_kv('Open Rate', fmt_coin2(msg['open_rate'], msg['quote_currency']))}\n"
        )
        if msg["type"] == RPCMessageType.EXIT and msg["current_rate"]:
            current_rate = fmt_coin2(msg["current_rate"], msg["quote_currency"])
            message += f"{_kv('Current Rate', current_rate)}\n"
            if msg["order_rate"]:
                exit_rate = fmt_coin2(msg["order_rate"], msg["quote_currency"])
                message += f"{_kv('Exit Rate', exit_rate)}"
        elif msg["type"] == RPCMessageType.EXIT_FILL:
            exit_rate = fmt_coin2(msg["close_rate"], msg["quote_currency"])
            message += f"{_kv('Exit Rate', exit_rate)}"

        if is_sub_trade:
            stake_amount_fiat = self.__format_profit_fiat(msg, "stake_amount")

            rem = fmt_coin(msg["stake_amount"], msg["quote_currency"])
            message += f"\n{_kv('Remaining', f'{rem}{stake_amount_fiat}')}"
        else:
            message += f"\n{_kv('Duration', f'{duration} ({duration_min:.1f} min)')}"
        return message

    def __format_profit_fiat(
        self, msg: RPCExitMsg, key: Literal["stake_amount", "profit_amount", "cumulative_profit"]
    ) -> str:
        """
        Format Fiat currency to append to regular profit output
        :param msg: exit message
        :param key: key in msg holding the stake-currency amount to convert
        """
        profit_fiat_extra = ""
        if self._rpc._fiat_converter and (fiat_currency := msg.get("fiat_currency")):
            profit_fiat = self._rpc._fiat_converter.convert_amount(
                msg[key], msg["stake_currency"], fiat_currency
            )
            profit_fiat_extra = f" / {profit_fiat:.3f} {fiat_currency}"
        return profit_fiat_extra

    def _format_liquidation_warning_msg(self, msg: RPCLiquidationWarningMsg) -> str:
        quote_currency = msg["quote_currency"]
        direction = msg["direction"]
        if msg.get("leverage") and msg.get("leverage", 1.0) != 1.0:
            direction += f" ({msg['leverage']:.3g}x)"

        if msg["margin_mode"] == "cross":
            single = msg["positions_at_risk"] == 1
            headline = (
                f"\N{WARNING SIGN} <b>{self._exchange_from_msg(msg)}:</b> "
                f"{msg['positions_at_risk']} of {msg['open_positions']} positions "
                f"{'is' if single else 'are'} approaching "
                f"{'its' if single else 'their'} liquidation stop\n"
                f"{_kv('Closest', msg['pair'])} (#{msg['trade_id']})\n"
            )
            advice = (
                "In cross margin all positions share the same collateral. Adding margin moves "
                "the liquidation stop away from all of them - without it freqtrade will exit "
                "each position as it reaches its own stop."
            )
        else:
            headline = (
                f"\N{WARNING SIGN} <b>{self._exchange_from_msg(msg)}:</b> "
                f"<code>{msg['pair']}</code> (#{msg['trade_id']}) is approaching its liquidation "
                "stop\n"
            )
            advice = (
                "In isolated margin this position's collateral is fixed - adding funds to "
                "your account will not move its liquidation stop. Reduce or close the "
                "position, or add margin to it directly on the exchange - freqtrade picks "
                "the changed liquidation price up on the next order fill for this trade."
            )

        return (
            headline + f"{_kv('Direction', direction)}\n"
            f"{_kv('Current Rate', fmt_coin2(msg['current_rate'], quote_currency))}\n"
            f"{_kv('Liquidation Stop', fmt_coin2(msg['liquidation_price'], quote_currency))}\n"
            f"{_kv('Remaining', f'{msg["remaining_ratio"]:.2%}')} of the price move the "
            "margin covers\n\n"
            "This is freqtrade's own liquidation, placed ahead of the exchange's liquidation "
            "price by <code>liquidation_buffer</code> - it is not an exchange liquidation. "
            f"{advice}"
        )

    def compose_message(self, msg: RPCSendMsg) -> str | None:
        if msg["type"] == RPCMessageType.ENTRY or msg["type"] == RPCMessageType.ENTRY_FILL:
            message = self._format_entry_msg(msg)

        elif msg["type"] == RPCMessageType.EXIT or msg["type"] == RPCMessageType.EXIT_FILL:
            message = self._format_exit_msg(msg)

        elif (
            msg["type"] == RPCMessageType.ENTRY_CANCEL or msg["type"] == RPCMessageType.EXIT_CANCEL
        ):
            message_side = "enter" if msg["type"] == RPCMessageType.ENTRY_CANCEL else "exit"
            message = (
                f"\N{WARNING SIGN} <b>{self._exchange_from_msg(msg)}:</b> "
                f"Cancelling {'partial ' if msg.get('sub_trade') else ''}"
                f"{message_side} Order for {msg['pair']} "
                f"(#{msg['trade_id']}). Reason: {escape(str(msg['reason']))}."
            )

        elif msg["type"] == RPCMessageType.PROTECTION_TRIGGER:
            message = (
                f"<b>Protection</b> triggered due to {escape(str(msg['reason']))}. "
                f"<code>{msg['pair']}</code> will be locked until "
                f"<code>{msg['lock_end_time']}</code>."
            )

        elif msg["type"] == RPCMessageType.PROTECTION_TRIGGER_GLOBAL:
            message = (
                f"<b>Protection</b> triggered due to {escape(str(msg['reason']))}. "
                f"<b>All pairs</b> will be locked until <code>{msg['lock_end_time']}</code>."
            )

        elif msg["type"] == RPCMessageType.LIQUIDATION_WARNING:
            message = self._format_liquidation_warning_msg(msg)

        elif msg["type"] == RPCMessageType.STATUS:
            message = f"*Status:* `{msg['status']}`"

        elif msg["type"] == RPCMessageType.WARNING:
            message = f"\N{WARNING SIGN} *Warning:* `{msg['status']}`"
        elif msg["type"] == RPCMessageType.EXCEPTION:
            # Errors will contain exceptions, which are wrapped in triple ticks.
            message = f"\N{WARNING SIGN} *ERROR:* \n {msg['status']}"

        elif msg["type"] == RPCMessageType.STARTUP:
            message = f"{msg['status']}"
        elif msg["type"] == RPCMessageType.STRATEGY_MSG:
            message = f"{msg['msg']}"
        else:
            logger.debug("Unknown message type: %s", msg["type"])
            return None
        return message

    def _message_loudness(self, msg: RPCSendMsg) -> str:
        """
        Determine the loudness of the message - on, off or silent
        :param msg: message to be sent
        """
        default_noti = "on"

        msg_type = msg["type"]
        noti = ""
        if msg["type"] == RPCMessageType.EXIT or msg["type"] == RPCMessageType.EXIT_FILL:
            sell_noti = (
                self._config["telegram"].get("notification_settings", {}).get(str(msg_type), {})
            )

            # For backward compatibility sell still can be string
            if isinstance(sell_noti, str):
                noti = sell_noti
            else:
                default_noti = sell_noti.get("*", default_noti)
                noti = sell_noti.get(str(msg["exit_reason"]), default_noti)
        else:
            noti = (
                self._config["telegram"]
                .get("notification_settings", {})
                .get(str(msg_type), default_noti)
            )

        return noti

    def send_msg(self, msg: RPCSendMsg) -> None:
        """
        Send a message to telegram channel
        :param msg: message to be sent
        """
        noti = self._message_loudness(msg)

        if noti == "off":
            logger.info(f"Notification '{msg['type']}' not sent.")
            # Notification disabled
            return

        message = self.compose_message(deepcopy(msg))
        if message:
            # These carry text composed outside of this module, which still uses (legacy) markdown.
            parse_mode = (
                ParseMode.MARKDOWN
                if msg["type"]
                in (
                    RPCMessageType.STATUS,
                    RPCMessageType.WARNING,
                    RPCMessageType.EXCEPTION,
                    RPCMessageType.STARTUP,
                    RPCMessageType.STRATEGY_MSG,
                )
                else ParseMode.HTML
            )
            asyncio.run_coroutine_threadsafe(
                self._send_msg(
                    message, parse_mode=parse_mode, disable_notification=(noti == "silent")
                ),
                self._loop,
            )

    def _get_exit_emoji(self, msg: RPCExitMsg) -> str:
        """
        Get emoji for exit-messages
        :param msg: exit message
        """

        if float(msg["profit_ratio"]) >= 0.05:
            return "\N{ROCKET}"
        elif float(msg["profit_ratio"]) >= 0.0:
            return "\N{EIGHT SPOKED ASTERISK}"
        elif msg["exit_reason"] == "stop_loss":
            return "\N{WARNING SIGN}"
        else:
            return "\N{CROSS MARK}"

    def _prepare_order_details(self, filled_orders: list, quote_currency: str, is_open: bool):
        """
        Prepare details of trade with entry adjustment enabled
        :param filled_orders: list of order dicts of the trade
        :param quote_currency: quote currency of the pair
        :param is_open: whether the trade is still open
        """
        lines_detail: list[str] = []
        if len(filled_orders) > 0:
            first_avg = filled_orders[0]["safe_price"]
        order_nr = 0
        for order in filled_orders:
            lines: list[str] = []
            if order["is_open"] is True:
                continue
            order_nr += 1
            wording = "Entry" if order["ft_is_entry"] else "Exit"

            cur_entry_amount = order["filled"] or order["amount"]
            cur_entry_average = order["safe_price"]
            lines.append("  ")
            lines.append(f"<b>{wording} #{order_nr}:</b>")
            if order_nr == 1:
                lines.append(
                    f"<b>Amount:</b> {round_value(cur_entry_amount, 8)} "
                    f"({fmt_coin(order['cost'], quote_currency)})"
                )
                lines.append(f"<b>Average Price:</b> {round_value(cur_entry_average, 8)}")
            else:
                # TODO: This calculation ignores fees.
                price_to_1st_entry = (cur_entry_average - first_avg) / first_avg
                if is_open:
                    lines.append(f"({dt_humanize_delta(order['order_filled_date'])})")
                lines.append(
                    f"<b>Amount:</b> {round_value(cur_entry_amount, 8)} "
                    f"({fmt_coin(order['cost'], quote_currency)})"
                )
                lines.append(
                    f"<b>Average {wording} Price:</b> {round_value(cur_entry_average, 8)} "
                    f"({format_pct(price_to_1st_entry)} from 1st entry rate)"
                )
                lines.append(f"<b>Order Filled:</b> {order['order_filled_date']}")

            lines_detail.append("\n".join(lines))

        return lines_detail

    @authorized_only
    async def _order(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /order.
        Returns the orders of the trade
        :param update: message update
        """

        trade_ids = []
        if context.args and len(context.args) > 0:
            trade_ids = [int(i) for i in context.args if i.isnumeric()]

        results = self._rpc._rpc_trade_status(trade_ids=trade_ids)
        for r in results:
            lines = [f"<b>Order List for Trade #</b><code>{r['trade_id']}</code>"]

            lines_detail = self._prepare_order_details(
                r["orders"], r["quote_currency"], r["is_open"]
            )
            lines.extend(lines_detail if lines_detail else "")
            await self.__send_order_msg(lines, r)

    async def __send_order_msg(self, lines: list[str], r: dict[str, Any]) -> None:
        """
        Send order message, split into multiple messages if necessary.
        :param lines: message lines
        :param r: trade dict
        """
        msg = ""

        for line in lines:
            if line:
                if (len(msg) + len(line) + 1) < MAX_MESSAGE_LENGTH:
                    msg += line + "\n"
                else:
                    await self._send_msg(msg)
                    msg = (
                        f"<b>Order List for Trade #</b><code>{r['trade_id']}</code> - continued\n"
                        + line
                        + "\n"
                    )

        await self._send_msg(msg)

    @authorized_only
    async def _status(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /status.
        Returns the current trade status
        :param update: message update
        """

        if context.args and "table" in context.args:
            await self._status_table(update, context)
            return
        else:
            await self._status_msg(update, context)

    async def _status_msg(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for `/status` and `/status <id>`.
        :param update: message update
        """
        # Check if there's at least one numerical ID provided.
        # If so, try to get only these trades.
        trade_ids = []
        if context.args and len(context.args) > 0:
            trade_ids = [int(i) for i in context.args if i.isnumeric()]

        results = self._rpc._rpc_trade_status(trade_ids=trade_ids)
        position_adjust = self._config.get("position_adjustment_enable", False)
        max_entries = self._config.get("max_entry_position_adjustment", -1)
        for r in results:
            r["open_date_hum"] = dt_humanize_delta(r["open_date"])

            r["stake_amount_r"] = fmt_coin(r["stake_amount"], r["quote_currency"])
            r["max_stake_amount_r"] = fmt_coin(
                r["max_stake_amount"] or r["stake_amount"], r["quote_currency"]
            )
            r["profit_abs_r"] = fmt_coin(r["profit_abs"], r["quote_currency"])
            r["realized_profit_r"] = fmt_coin(r["realized_profit"], r["quote_currency"])
            r["total_profit_abs_r"] = fmt_coin(r["total_profit_abs"], r["quote_currency"])
            lines = [
                _kv("Trade ID", r["trade_id"])
                + (f" <code>(since {r['open_date_hum']})</code>" if r["is_open"] else ""),
                _kv("Current Pair", r["pair"]),
                (
                    "<b>Direction:</b> "
                    f"{'<code>Short</code>' if r.get('is_short') else '<code>Long</code>'}"
                    + (f" <code> ({r['leverage']}x)</code>" if r.get("leverage") else "")
                ),
                _kv("Amount", f"{r['amount']} ({r['stake_amount_r']})"),
                f"{_kv('Total invested', r['max_stake_amount_r'])}" if position_adjust else "",
                f"{_kv('Enter Tag', r['enter_tag'])}" if r["enter_tag"] else "",
                (f"{_kv('Exit Reason', r['exit_reason'])}" if r.get("exit_reason") else ""),
            ]

            if position_adjust:
                max_buy_str = f"/{max_entries + 1}" if (max_entries > 0) else ""
                lines.extend(
                    [
                        _kv("Number of Entries", f"{r['nr_of_successful_entries']}{max_buy_str}"),
                        _kv("Number of Exits", r["nr_of_successful_exits"]),
                    ]
                )

            lines.extend(
                [
                    _kv("Open Rate", round_value(r["open_rate"], 8)),
                    (_kv("Close Rate", round_value(r["close_rate"], 8)) if r["close_rate"] else ""),
                    _kv("Open Date", r["open_date"]),
                    f"{_kv('Close Date', r['close_date'])}" if r["close_date"] else "",
                    (
                        f" \n{_kv('Current Rate', round_value(r['current_rate'], 8))}"
                        if r["is_open"]
                        else ""
                    ),
                    ("<b>Unrealized Profit:</b> " if r["is_open"] else "<b>Close Profit: </b>")
                    + f"<code>{format_pct(r['profit_ratio'])}</code> "
                    f"<code>({r['profit_abs_r']})</code>",
                ]
            )

            if r["is_open"]:
                if (
                    r.get("realized_profit") is not None
                    and r.get("realized_profit_ratio") is not None
                ):
                    lines.append(
                        _kv(
                            "Realized Profit",
                            f"{format_pct(r['realized_profit_ratio'])} ({r['realized_profit_r']})",
                        )
                    )
                if r.get("total_profit_ratio") is not None:
                    lines.append(
                        _kv(
                            "Total Profit",
                            f"{format_pct(r['total_profit_ratio'])} ({r['total_profit_abs_r']})",
                        )
                    )

                # Append empty line to improve readability
                lines.append(" ")
                # Adding liquidation only if it is not None
                if liquidation := r.get("liquidation_price"):
                    lines.append(_kv("Liquidation", round_value(liquidation, 8)))

                if (
                    r["stop_loss_abs"] != r["initial_stop_loss_abs"]
                    and r["initial_stop_loss_ratio"] is not None
                ):
                    # Adding initial stoploss only if it is different from stoploss
                    lines.append(
                        "<b>Initial Stoploss:</b> "
                        f"<code>{round_value(r['initial_stop_loss_abs'], 8)}</code> "
                        f"<code>({format_pct(r['initial_stop_loss_ratio'])})</code>"
                    )

                # Adding stoploss and stoploss percentage only if it is not None
                lines.append(
                    f"{_kv('Stoploss', round_value(r['stop_loss_abs'], 8))} "
                    + (
                        f"<code>({format_pct(r['stop_loss_ratio'])})</code>"
                        if r["stop_loss_ratio"]
                        else ""
                    )
                )
                lines.append(
                    "<b>Stoploss distance:</b> "
                    f"<code>{round_value(r['stoploss_current_dist'], 8)}</code> "
                    f"<code>({format_pct(r['stoploss_current_dist_ratio'])})</code>"
                )
                if open_orders := r.get("open_orders"):
                    lines.append(
                        _kv("Open Order", open_orders)
                        + (
                            f"- <code>{r['exit_order_status']}</code>"
                            if r["exit_order_status"]
                            else ""
                        )
                    )

            await self.__send_status_msg(lines, r)

    async def __send_status_msg(self, lines: list[str], r: dict[str, Any]) -> None:
        """
        Send status message, split into multiple messages if necessary.
        :param lines: message lines
        :param r: trade dict
        """
        msg = ""

        for line in lines:
            if line:
                if (len(msg) + len(line) + 1) < MAX_MESSAGE_LENGTH:
                    msg += line + "\n"
                else:
                    await self._send_msg(msg)
                    msg = f"{_kv('Trade ID', r['trade_id'])} - continued\n" + line + "\n"

        await self._send_msg(msg)

    @authorized_only
    async def _status_table(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /status table.
        Returns the current trade status in table format
        :param update: message update
        """
        fiat_currency = self._config.get("fiat_display_currency", "")
        statlist, head, fiat_profit_sum, fiat_total_profit_sum = self._rpc._rpc_status_table(
            self._config["stake_currency"], fiat_currency
        )

        show_total = not isnan(fiat_profit_sum) and len(statlist) > 1
        show_total_realized = (
            not isnan(fiat_total_profit_sum) and len(statlist) > 1 and fiat_profit_sum
        ) != fiat_total_profit_sum
        max_trades_per_msg = 50
        """
        Calculate the number of messages of 50 trades per message
        0.99 is used to make sure that there are no extra (empty) messages
        As an example with 50 trades, there will be int(50/50 + 0.99) = 1 message
        """
        messages_count = max(int(len(statlist) / max_trades_per_msg + 0.99), 1)
        for i in range(messages_count):
            trades = statlist[i * max_trades_per_msg : (i + 1) * max_trades_per_msg]
            if show_total and i == messages_count - 1:
                # append total line
                trades.append(["Total", "", "", f"{fiat_profit_sum:.2f} {fiat_currency}"])
                if show_total_realized:
                    trades.append(
                        [
                            "Total",
                            "(incl. realized Profits)",
                            "",
                            f"{fiat_total_profit_sum:.2f} {fiat_currency}",
                        ]
                    )

            message = tabulate(trades, headers=head, tablefmt="simple")
            if show_total and i == messages_count - 1:
                # insert separators line between Total
                lines = message.split("\n")
                offset = 2 if show_total_realized else 1
                message = "\n".join(lines[:-offset] + [lines[1]] + lines[-offset:])
            await self._send_msg(
                f"<pre>{message}</pre>",
                parse_mode=ParseMode.HTML,
                reload_able=True,
                callback_path="update_status_table",
                query=update.callback_query,
            )

    async def _timeunit_stats(self, update: Update, context: CallbackContext, unit: str) -> None:
        """
        Common handler for /daily, /weekly and /monthly.
        Returns the profit (in stake currency) over the last n time units.
        :param update: message update
        :param unit: time unit - one of "days", "weeks" or "months"
        """

        vals = {
            "days": TimeunitMappings("Day", "Daily", "days", "update_daily", 7, "%Y-%m-%d"),
            "weeks": TimeunitMappings(
                "Monday", "Weekly", "weeks (starting from Monday)", "update_weekly", 8, "%Y-%m-%d"
            ),
            "months": TimeunitMappings("Month", "Monthly", "months", "update_monthly", 6, "%Y-%m"),
        }
        val = vals[unit]

        stake_cur = self._config["stake_currency"]
        fiat_disp_cur = self._config.get("fiat_display_currency", "")
        try:
            timescale = int(context.args[0]) if context.args else val.default
        except (TypeError, ValueError, IndexError):
            timescale = val.default
        stats = self._rpc._rpc_timeunit_profit(timescale, stake_cur, fiat_disp_cur, unit)
        stats_tab = tabulate(
            [
                [
                    f"{period['date']:{val.dateformat}} ({period['trade_count']})",
                    f"{fmt_coin(period['abs_profit'], stats['stake_currency'])}",
                    f"{period['fiat_value']:.2f} {stats['fiat_display_currency']}",
                    f"{format_pct(period['rel_profit'])}",
                ]
                for period in stats["data"]
            ],
            headers=[
                f"{val.header} (count)",
                f"{stake_cur}",
                f"{fiat_disp_cur}",
                "Profit %",
                "Trades",
            ],
            tablefmt="simple",
        )
        message = (
            f"<b>{val.message} Profit over the last {timescale} {val.message2}</b>:\n"
            f"<pre>{stats_tab}</pre>"
        )
        await self._send_msg(
            message,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path=val.callback,
            query=update.callback_query,
        )

    @authorized_only(show_typing=True)
    async def _daily(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /daily <n>
        Returns a daily profit (in stake currency) over the last n days.
        :param update: message update
        """
        await self._timeunit_stats(update, context, "days")

    @authorized_only(show_typing=True)
    async def _weekly(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /weekly <n>
        Returns a weekly profit (in stake currency) over the last n weeks.
        :param update: message update
        """
        await self._timeunit_stats(update, context, "weeks")

    @authorized_only(show_typing=True)
    async def _monthly(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /monthly <n>
        Returns a monthly profit (in stake currency) over the last n months.
        :param update: message update
        """
        await self._timeunit_stats(update, context, "months")

    def _format_profit_message(
        self,
        stats: dict,
        stake_cur: str,
        fiat_disp_cur: str,
        timescale: int | None = None,
        direction: str | None = None,
    ) -> str:
        """
        Format profit statistics message for telegram.

        :param stats: Trade statistics dictionary
        :param stake_cur: Stake currency
        :param fiat_disp_cur: Fiat display currency
        :param timescale: Optional timescale filter
        :param direction: Optional direction filter ('long', 'short', or None for all)
        :return: Formatted markdown message
        """
        # Extract common variables
        profit_closed_coin = stats["profit_closed_coin"]
        profit_closed_ratio_mean = stats["profit_closed_ratio_mean"]
        profit_closed_percent = stats["profit_closed_percent"]
        profit_closed_fiat = stats["profit_closed_fiat"]
        profit_all_coin = stats["profit_all_coin"]
        profit_all_ratio_mean = stats["profit_all_ratio_mean"]
        profit_all_percent = stats["profit_all_percent"]
        profit_all_fiat = stats["profit_all_fiat"]
        trade_count = stats["trade_count"]
        first_trade_date = f"{stats['first_trade_humanized']} ({stats['first_trade_date']})"
        latest_trade_date = f"{stats['latest_trade_humanized']} ({stats['latest_trade_date']})"
        first_trade_label = "Showing Profit since" if timescale else "First Trade opened"
        avg_duration = stats["avg_duration"]
        best_pair = stats["best_pair"]
        best_pair_profit_ratio = stats["best_pair_profit_ratio"]
        best_pair_profit_abs = fmt_coin(stats["best_pair_profit_abs"], stake_cur)
        winrate = stats["winrate"]
        expectancy = stats["expectancy"]
        expectancy_ratio = stats["expectancy_ratio"]

        # Direction-specific labels
        direction_label = f" {direction}" if direction else ""
        no_trades_msg = (
            f"No{direction_label} trades yet.\n{_kv('Bot started', stats['bot_start_date'])}"
        )
        no_closed_msg = f"<code>No closed{direction_label} trade</code> \n"
        closed_roi_label = f"<b>ROI:</b> Closed{direction_label} trades"
        all_roi_label = f"<b>ROI:</b> All{direction_label} trades"

        if stats["trade_count"] == 0:
            return no_trades_msg

        # Build message
        if stats["closed_trade_count"] > 0:
            fiat_closed_trades = (
                f"∙ <code>{fmt_coin(profit_closed_fiat, fiat_disp_cur)}</code>\n"
                if fiat_disp_cur
                else ""
            )
            markdown_msg = (
                f"{closed_roi_label}\n"
                f"∙ <code>{fmt_coin(profit_closed_coin, stake_cur)} "
                f"({format_pct(profit_closed_ratio_mean)}) "
                f"({profit_closed_percent} \N{GREEK CAPITAL LETTER SIGMA}%)</code>\n"
                f"{fiat_closed_trades}"
            )
        else:
            markdown_msg = no_closed_msg

        fiat_all_trades = (
            f"∙ <code>{fmt_coin(profit_all_fiat, fiat_disp_cur)}</code>\n" if fiat_disp_cur else ""
        )
        markdown_msg += (
            f"{all_roi_label}\n"
            f"∙ <code>{fmt_coin(profit_all_coin, stake_cur)} "
            f"({format_pct(profit_all_ratio_mean)}) "
            f"({profit_all_percent} \N{GREEK CAPITAL LETTER SIGMA}%)</code>\n"
            f"{fiat_all_trades}"
            f"{_kv('Total Trade Count', trade_count)}\n"
            f"{_kv('Bot started', stats['bot_start_date'])}\n"
            f"{_kv(first_trade_label, first_trade_date)}\n"
            f"{_kv('Latest Trade opened', latest_trade_date)}\n"
            f"{_kv('Win / Loss', f'{stats["winning_trades"]} / {stats["losing_trades"]}')}\n"
            f"{_kv('Winrate', format_pct(winrate))}\n"
            f"{_kv('Expectancy (Ratio)', f'{expectancy:.2f} ({expectancy_ratio:.2f})')}"
        )

        if stats["closed_trade_count"] > 0:
            best_performing = (
                f"{best_pair}: {best_pair_profit_abs} ({format_pct(best_pair_profit_ratio)})"
            )
            max_drawdown = (
                f"{format_pct(stats['max_drawdown'])} "
                f"({fmt_coin(stats['max_drawdown_abs'], stake_cur)})"
            )
            current_drawdown = (
                f"{format_pct(stats['current_drawdown'])} "
                f"({fmt_coin(stats['current_drawdown_abs'], stake_cur)})"
            )
            markdown_msg += (
                f"\n{_kv('Avg. Duration', avg_duration)}\n"
                f"{_kv('Best Performing', best_performing)}\n"
                f"{_kv('Trading volume', fmt_coin(stats['trading_volume'], stake_cur))}\n"
                f"{_kv('Profit factor', f'{stats["profit_factor"]:.2f}')}\n"
                f"{_kv('Max Drawdown', max_drawdown)}\n"
                f"    from <code>{stats['max_drawdown_start']} "
                f"({fmt_coin(stats['drawdown_high'], stake_cur)})</code>\n"
                f"    to <code>{stats['max_drawdown_end']} "
                f"({fmt_coin(stats['drawdown_low'], stake_cur)})</code>\n"
                f"{_kv('Current Drawdown', current_drawdown)}\n"
                f"    from <code>{stats['current_drawdown_start']} "
                f"({fmt_coin(stats['current_drawdown_high'], stake_cur)})</code>\n"
            )

        return markdown_msg

    async def _profit_handler(
        self,
        update: Update,
        context: CallbackContext,
        direction: str | None = None,
    ) -> None:
        """
        Common handler for profit commands.

        :param update: Telegram update
        :param context: Callback context
        :param direction: Trade direction filter ('long', 'short', or None)
        """
        stake_cur = self._config["stake_currency"]
        fiat_disp_cur = self._config.get("fiat_display_currency", "")

        start_date = dt_from_ts(0)
        timescale = None
        try:
            if context.args:
                if not direction:
                    arg = context.args[0].lower()
                    if arg in ("short", "long"):
                        direction = arg
                        context.args.pop(0)  # Remove direction from args
                timescale = int(context.args[0]) - 1
                today_start = datetime.combine(dt_now().date(), datetime.min.time())
                start_date = today_start - timedelta(days=timescale)
        except (TypeError, ValueError, IndexError):
            pass

        # Get stats with optional direction filter
        stats_kwargs = {
            "stake_currency": stake_cur,
            "fiat_display_currency": fiat_disp_cur,
            "start_date": start_date,
        }
        if direction:
            stats_kwargs["direction"] = direction

        stats = self._rpc._rpc_trade_statistics(**stats_kwargs)
        markdown_msg = self._format_profit_message(
            stats, stake_cur, fiat_disp_cur, timescale, direction
        )

        await self._send_msg(
            markdown_msg,
            reload_able=True,
            callback_path="update_profit" if not direction else f"update_profit_{direction}",
            query=update.callback_query,
        )

    @authorized_only(show_typing=True)
    async def _profit(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /profit.
        Returns a cumulative profit statistics.
        :param update: message update
        """
        await self._profit_handler(update, context)

    @authorized_only(show_typing=True)
    async def _profit_long(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /profit_long.
        Returns cumulative profit statistics for long trades.
        :param update: message update
        """
        await self._profit_handler(update, context, direction="long")

    @authorized_only(show_typing=True)
    async def _profit_short(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /profit_short.
        Returns cumulative profit statistics for short trades.
        :param update: message update
        """
        await self._profit_handler(update, context, direction="short")

    @authorized_only(show_typing=True)
    async def _stats(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /stats
        Show stats of recent trades
        :param update: message update
        """
        stats = self._rpc._rpc_stats()

        reason_map = {
            "roi": "ROI",
            "stop_loss": "Stoploss",
            "trailing_stop_loss": "Trail. Stop",
            "stoploss_on_exchange": "Stoploss",
            "exit_signal": "Exit Signal",
            "force_exit": "Force Exit",
            "emergency_exit": "Emergency Exit",
        }
        exit_reasons_tabulate = [
            [reason_map.get(reason, reason), sum(count.values()), count["wins"], count["losses"]]
            for reason, count in stats["exit_reasons"].items()
        ]
        exit_reasons_msg = "No trades yet."
        for reason in chunks(exit_reasons_tabulate, 25):
            exit_reasons_msg = tabulate(reason, headers=["Exit Reason", "Exits", "Wins", "Losses"])
            if len(exit_reasons_tabulate) > 25:
                await self._send_msg(f"<pre>{escape(exit_reasons_msg)}</pre>")
                exit_reasons_msg = ""

        durations = stats["durations"]
        duration_msg = tabulate(
            [
                [
                    "Wins",
                    (
                        str(timedelta(seconds=durations["wins"]))
                        if durations["wins"] is not None
                        else "N/A"
                    ),
                ],
                [
                    "Losses",
                    (
                        str(timedelta(seconds=durations["losses"]))
                        if durations["losses"] is not None
                        else "N/A"
                    ),
                ],
            ],
            headers=["", "Avg. Duration"],
        )
        msg = f"<pre>{escape(exit_reasons_msg)}</pre>\n<pre>{duration_msg}</pre>"

        await self._send_msg(msg)

    @authorized_only(show_typing=True)
    async def _balance(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /balance
        :param update: message update
        """
        full_result = context.args and "full" in context.args
        result = self._rpc._rpc_balance(
            self._config["stake_currency"], self._config.get("fiat_display_currency", "")
        )

        balance_dust_level = self._config["telegram"].get("balance_dust_level", 0.0)
        if not balance_dust_level:
            balance_dust_level = DUST_PER_COIN.get(self._config["stake_currency"], 1.0)

        output = ""
        if self._config["dry_run"]:
            output += "<b>Warning:</b> Simulated balances in Dry Mode.\n"
        starting_cap = fmt_coin(result["starting_capital"], self._config["stake_currency"])
        output += f"Starting capital: <code>{starting_cap}</code>"
        starting_cap_fiat = (
            fmt_coin(result["starting_capital_fiat"], self._config["fiat_display_currency"])
            if result["starting_capital_fiat"] > 0
            else ""
        )
        output += (
            (f" <code>, {starting_cap_fiat}</code>.\n")
            if result["starting_capital_fiat"] > 0
            else ".\n"
        )

        total_dust_balance = 0
        total_dust_currencies = 0
        for curr in result["currencies"]:
            curr_output = ""
            if (curr["is_position"] or curr["est_stake"] > balance_dust_level) and (
                full_result or curr["is_bot_managed"]
            ):
                if curr["is_position"]:
                    curr_output = (
                        f"<b>{curr['currency']}:</b>\n"
                        f"\t<code>{curr['side']}: {round_value(curr['position'], 8)}</code>\n"
                        f"\t<code>Est. {curr['stake']}: "
                        f"{fmt_coin(curr['est_stake'], curr['stake'], False)}</code>\n"
                    )
                else:
                    est_stake = fmt_coin(
                        curr["est_stake" if full_result else "est_stake_bot"], curr["stake"], False
                    )

                    curr_output = (
                        f"<b>{curr['currency']}:</b>\n"
                        "\t<code>Available: "
                        f"{fmt_coin(curr['free'], curr['currency'], False)}</code>\n"
                        "\t<code>Balance: "
                        f"{fmt_coin(curr['balance'], curr['currency'], False)}</code>\n"
                        "\t<code>Pending: "
                        f"{fmt_coin(curr['used'], curr['currency'], False)}</code>\n"
                        "\t<code>Bot Owned: "
                        f"{fmt_coin(curr['bot_owned'], curr['currency'], False)}</code>\n"
                        f"\t<code>Est. {curr['stake']}: {est_stake}</code>\n"
                    )

            elif curr["est_stake"] <= balance_dust_level:
                total_dust_balance += curr["est_stake"]
                total_dust_currencies += 1

            # Handle overflowing message length
            if len(output + curr_output) >= MAX_MESSAGE_LENGTH:
                await self._send_msg(output)
                output = curr_output
            else:
                output += curr_output

        if total_dust_balance > 0:
            output += (
                f"<b>{total_dust_currencies} Other "
                f"{plural(total_dust_currencies, 'Currency', 'Currencies')} "
                f"(&lt; {balance_dust_level} {result['stake']}):</b>\n"
                f"\t<code>Est. {result['stake']}: "
                f"{fmt_coin(total_dust_balance, result['stake'], False)}</code>\n"
            )
        tc = result["trade_count"] > 0
        stake_improve = (
            f" <code>({format_pct(result['starting_capital_ratio'])})</code>" if tc else ""
        )
        fiat_val = (
            f" <code>({format_pct(result['starting_capital_fiat_ratio'])})</code>" if tc else ""
        )
        value = fmt_coin(result["value" if full_result else "value_bot"], result["symbol"], False)
        total_stake = fmt_coin(
            result["total" if full_result else "total_bot"], result["stake"], False
        )
        fiat_estimated_value = (
            f"\t<code>{result['symbol']}: {value}</code>{fiat_val}\n" if result["symbol"] else ""
        )
        output += (
            f"\n<b>Estimated Value{' (Bot managed assets only)' if not full_result else ''}</b>:\n"
            f"\t<code>{result['stake']}: {total_stake}</code>{stake_improve}\n"
            f"{fiat_estimated_value}"
        )
        await self._send_msg(
            output, reload_able=True, callback_path="update_balance", query=update.callback_query
        )

    @authorized_only
    async def _start(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /start.
        Starts the bot
        :param update: message update
        """
        msg = self._rpc._rpc_start()
        await self._send_msg(f"Status: <code>{escape(str(msg['status']))}</code>")

    @authorized_only
    async def _stop(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /stop.
        Stops the bot
        :param update: message update
        """
        msg = self._rpc._rpc_stop()
        await self._send_msg(f"Status: <code>{escape(str(msg['status']))}</code>")

    @authorized_only
    async def _reload_config(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /reload_config.
        Triggers a config file reload
        :param update: message update
        """
        msg = self._rpc._rpc_reload_config()
        await self._send_msg(f"Status: <code>{escape(str(msg['status']))}</code>")

    @authorized_only
    async def _pause(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /stop_buy /stop_entry and /pause.
        Sets bot state to paused
        :param update: message update
        """
        msg = self._rpc._rpc_pause()
        await self._send_msg(f"Status: <code>{escape(str(msg['status']))}</code>")

    @authorized_only
    async def _reload_trade_from_exchange(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /reload_trade <tradeid>.
        :param update: message update
        """
        if not context.args or len(context.args) == 0:
            raise RPCException("Trade-id not set.")
        trade_id = int(context.args[0])
        msg = self._rpc._rpc_reload_trade_from_exchange(trade_id)
        await self._send_msg(f"Status: <code>{escape(str(msg['status']))}</code>")

    @authorized_only
    async def _force_exit(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /forceexit <id>.
        Sells the given trade at current price
        :param update: message update
        """

        if context.args:
            trade_id = context.args[0]
            await self._force_exit_action(trade_id)
        else:
            fiat_currency = self._config.get("fiat_display_currency", "")
            try:
                statlist, _, _, _ = self._rpc._rpc_status_table(
                    self._config["stake_currency"], fiat_currency
                )
            except RPCException:
                await self._send_msg(msg="No open trade found.")
                return
            trades = []
            for trade in statlist:
                trades.append((trade[0], f"{trade[0]} {trade[1]} {trade[2]} {trade[3]}"))

            trade_buttons = [
                InlineKeyboardButton(text=trade[1], callback_data=f"force_exit__{trade[0]}")
                for trade in trades
            ]
            buttons_aligned = self._layout_inline_keyboard(trade_buttons, cols=1)

            buttons_aligned.append(
                [
                    InlineKeyboardButton(
                        text="Cancel",
                        callback_data="force_exit__cancel",
                        style=KeyboardButtonStyle.DANGER,
                    )
                ]
            )
            await self._send_msg(msg="Which trade?", keyboard=buttons_aligned)

    async def _force_exit_action(self, trade_id: str):
        if trade_id != "cancel":
            try:
                loop = asyncio.get_running_loop()
                # Workaround to avoid nested loops
                await loop.run_in_executor(None, safe_async_db(self._rpc._rpc_force_exit), trade_id)
            except RPCException as e:
                await self._send_msg(str(e), parse_mode=ParseMode.MARKDOWN)

    @authorized_only
    async def _force_exit_inline(self, update: Update, _: CallbackContext) -> None:
        if update.callback_query:
            query = update.callback_query
            if query.data and "__" in query.data:
                # Input data is "force_exit__<tradid|cancel>"
                trade_id = query.data.split("__")[1].split(" ")[0]
                if trade_id == "cancel":
                    await query.answer()
                    await query.edit_message_text(text="Force exit canceled.")
                    return
                trade: Trade | None = (
                    Trade.get_trades(trade_filter=Trade.id == int(trade_id)).first()
                    if trade_id.isdigit()
                    else None
                )
                await query.answer()
                if trade:
                    await query.edit_message_text(
                        text=f"Manually exiting Trade #{trade_id}, {trade.pair}"
                    )
                    await self._force_exit_action(trade_id)
                else:
                    await query.edit_message_text(text=f"Trade {trade_id} not found.")

    async def _force_enter_action(self, pair, price: float | None, order_side: SignalDirection):
        if pair != "cancel":
            try:

                @safe_async_db
                def _force_enter():
                    self._rpc._rpc_force_entry(pair, price, order_side=order_side)

                loop = asyncio.get_running_loop()
                # Workaround to avoid nested loops
                await loop.run_in_executor(None, _force_enter)
            except RPCException as e:
                logger.exception("Forcebuy error!")
                await self._send_msg(str(e), ParseMode.HTML)

    @authorized_only
    async def _force_enter_inline(self, update: Update, _: CallbackContext) -> None:
        if update.callback_query:
            query = update.callback_query
            if query.data and "__" in query.data:
                # Input data is "force_enter__<pair|cancel>_<side>"
                payload = query.data.split("__")[1]
                if payload == "cancel":
                    await query.answer()
                    await query.edit_message_text(text="Force enter canceled.")
                    return
                if payload and "_||_" in payload:
                    pair, side = payload.split("_||_")
                    order_side = SignalDirection(side)
                    await query.answer()
                    await query.edit_message_text(text=f"Manually entering {order_side} for {pair}")
                    await self._force_enter_action(pair, None, order_side)

    @staticmethod
    def _layout_inline_keyboard(
        buttons: list[InlineKeyboardButton], cols=3
    ) -> list[list[InlineKeyboardButton]]:
        return [buttons[i : i + cols] for i in range(0, len(buttons), cols)]

    @authorized_only
    async def _force_enter(
        self, update: Update, context: CallbackContext, order_side: SignalDirection
    ) -> None:
        """
        Handler for /forcelong <asset> <price> and `/forceshort <asset> <price>
        Buys a pair trade at the given or current price
        :param update: message update
        :param order_side: direction of the trade (long or short)
        """
        if context.args:
            pair = context.args[0]
            price = float(context.args[1]) if len(context.args) > 1 else None
            await self._force_enter_action(pair, price, order_side)
        else:
            try:
                # Don't offer pairs for a side the bot can't enter
                self._rpc._force_entry_side_validations(order_side == SignalDirection.SHORT)
            except RPCException as e:
                await self._send_msg(str(e), ParseMode.HTML)
                return
            whitelist = self._rpc._rpc_whitelist()["whitelist"]
            pair_buttons = [
                InlineKeyboardButton(
                    text=pair, callback_data=f"force_enter__{pair}_||_{order_side}"
                )
                for pair in sorted(whitelist)
            ]
            buttons_aligned = self._layout_inline_keyboard(pair_buttons)

            buttons_aligned.append(
                [
                    InlineKeyboardButton(
                        text="Cancel",
                        callback_data="force_enter__cancel",
                        style=KeyboardButtonStyle.DANGER,
                    )
                ]
            )
            await self._send_msg(
                msg="Which pair?", keyboard=buttons_aligned, query=update.callback_query
            )

    @authorized_only(show_typing=True)
    async def _trades(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /trades <n>
        Returns last n recent trades.
        :param update: message update
        """
        stake_cur = self._config["stake_currency"]
        try:
            nrecent = int(context.args[0]) if context.args else 10
        except (TypeError, ValueError, IndexError):
            nrecent = 10
        nonspot = self._config.get("trading_mode", TradingMode.SPOT) != TradingMode.SPOT
        trades = self._rpc._rpc_trade_history(nrecent)
        trades_tab = tabulate(
            [
                [
                    dt_humanize_delta(dt_from_ts(trade["close_timestamp"])),
                    (
                        f"{trade['pair']} (#{trade['trade_id']}"
                        f"{(' ' + ('S' if trade['is_short'] else 'L')) if nonspot else ''})"
                    ),
                    f"{format_pct(trade['close_profit'])} ({trade['close_profit_abs']})",
                ]
                for trade in trades["trades"]
            ],
            headers=[
                "Close Date",
                "Pair (ID L/S)" if nonspot else "Pair (ID)",
                f"Profit ({stake_cur})",
            ],
            tablefmt="simple",
        )
        message = f"<b>{min(trades['trades_count'], nrecent)} recent trades</b>:\n" + (
            f"<pre>{trades_tab}</pre>" if trades["trades_count"] > 0 else ""
        )
        await self._send_msg(message, parse_mode=ParseMode.HTML)

    @authorized_only
    async def _delete_trade(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /delete <id>.
        Delete the given trade
        :param update: message update
        """
        if not context.args or len(context.args) == 0:
            raise RPCException("Trade-id not set.")
        trade_id = int(context.args[0])
        msg = self._rpc._rpc_delete(trade_id)
        await self._send_msg(
            f"{escape(str(msg['result_msg']))}\n"
            "Please make sure to take care of this asset on the exchange manually."
        )

    @authorized_only
    async def _cancel_open_order(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /cancel_open_order <id>.
        Cancel open order for tradeid
        :param update: message update
        """
        if not context.args or len(context.args) == 0:
            raise RPCException("Trade-id not set.")
        trade_id = int(context.args[0])
        self._rpc._rpc_cancel_open_order(trade_id)
        await self._send_msg("Open order canceled.")

    @authorized_only(show_typing=True)
    async def _performance(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /performance.
        Shows a performance statistic from finished trades
        :param update: message update
        """
        trades = self._rpc._rpc_performance()
        output = "<b>Performance:</b>\n"
        for i, trade in enumerate(trades):
            stat_line = (
                f"{i + 1}.\t <code>{trade['pair']}\t"
                f"{fmt_coin(trade['profit_abs'], self._config['stake_currency'])} "
                f"({format_pct(trade['profit_ratio'])}) "
                f"({trade['count']})</code>\n"
            )

            if len(output + stat_line) >= MAX_MESSAGE_LENGTH:
                await self._send_msg(output, parse_mode=ParseMode.HTML)
                output = stat_line
            else:
                output += stat_line

        await self._send_msg(
            output,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path="update_performance",
            query=update.callback_query,
        )

    @authorized_only(show_typing=True)
    async def _enter_tag_performance(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /entries PAIR .
        Shows a performance statistic from finished trades
        :param update: message update
        """
        pair = None
        if context.args and isinstance(context.args[0], str):
            pair = context.args[0]

        trades = self._rpc._rpc_enter_tag_performance(pair)
        output = "<b>Entry Tag Performance:</b>\n"
        for i, trade in enumerate(trades):
            stat_line = (
                f"{i + 1}.\t <code>{escape(str(trade['enter_tag']))}\t"
                f"{fmt_coin(trade['profit_abs'], self._config['stake_currency'])} "
                f"({format_pct(trade['profit_ratio'])}) "
                f"({trade['count']})</code>\n"
            )

            if len(output + stat_line) >= MAX_MESSAGE_LENGTH:
                await self._send_msg(output, parse_mode=ParseMode.HTML)
                output = stat_line
            else:
                output += stat_line

        await self._send_msg(
            output,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path="update_enter_tag_performance",
            query=update.callback_query,
        )

    @authorized_only(show_typing=True)
    async def _exit_reason_performance(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /exits.
        Shows a performance statistic from finished trades
        :param update: message update
        """
        pair = None
        if context.args and isinstance(context.args[0], str):
            pair = context.args[0]

        trades = self._rpc._rpc_exit_reason_performance(pair)
        output = "<b>Exit Reason Performance:</b>\n"
        for i, trade in enumerate(trades):
            stat_line = (
                f"{i + 1}.\t <code>{escape(str(trade['exit_reason']))}\t"
                f"{fmt_coin(trade['profit_abs'], self._config['stake_currency'])} "
                f"({format_pct(trade['profit_ratio'])}) "
                f"({trade['count']})</code>\n"
            )

            if len(output + stat_line) >= MAX_MESSAGE_LENGTH:
                await self._send_msg(output, parse_mode=ParseMode.HTML)
                output = stat_line
            else:
                output += stat_line

        await self._send_msg(
            output,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path="update_exit_reason_performance",
            query=update.callback_query,
        )

    @authorized_only(show_typing=True)
    async def _mix_tag_performance(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /mix_tags.
        Shows a performance statistic from finished trades
        :param update: message update
        """
        pair = None
        if context.args and isinstance(context.args[0], str):
            pair = context.args[0]

        trades = self._rpc._rpc_mix_tag_performance(pair)
        output = "<b>Mix Tag Performance:</b>\n"
        for i, trade in enumerate(trades):
            stat_line = (
                f"{i + 1}.\t <code>{escape(str(trade['mix_tag']))}\t"
                f"{fmt_coin(trade['profit_abs'], self._config['stake_currency'])} "
                f"({format_pct(trade['profit_ratio'])}) "
                f"({trade['count']})</code>\n"
            )

            if len(output + stat_line) >= MAX_MESSAGE_LENGTH:
                await self._send_msg(output, parse_mode=ParseMode.HTML)
                output = stat_line
            else:
                output += stat_line

        await self._send_msg(
            output,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path="update_mix_tag_performance",
            query=update.callback_query,
        )

    @authorized_only
    async def _count(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /count.
        Returns the number of trades running
        :param update: message update
        """
        counts = self._rpc._rpc_count()
        message = tabulate(
            {k: [v] for k, v in counts.items()},
            headers=["current", "max", "total stake"],
            tablefmt="simple",
        )
        message = f"<pre>{message}</pre>"
        logger.debug(message)
        await self._send_msg(
            message,
            parse_mode=ParseMode.HTML,
            reload_able=True,
            callback_path="update_count",
            query=update.callback_query,
        )

    @authorized_only
    async def _locks(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /locks.
        Returns the currently active locks
        :param update: message update
        """
        rpc_locks = self._rpc._rpc_locks()
        if not rpc_locks["locks"]:
            await self._send_msg("No active locks.", parse_mode=ParseMode.HTML)

        for locks in chunks(rpc_locks["locks"], 25):
            message = tabulate(
                [
                    [lock["id"], lock["pair"], lock["lock_end_time"], lock["reason"]]
                    for lock in locks
                ],
                headers=["ID", "Pair", "Until", "Reason"],
                tablefmt="simple",
            )
            message = f"<pre>{escape(message)}</pre>"
            logger.debug(message)
            await self._send_msg(message, parse_mode=ParseMode.HTML)

    @authorized_only
    async def _delete_locks(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /delete_locks.
        Deletes the given lock (by id or pair) and shows the remaining locks
        :param update: message update
        """
        arg = context.args[0] if context.args and len(context.args) > 0 else None
        lockid = None
        pair = None
        if arg:
            try:
                lockid = int(arg)
            except ValueError:
                pair = arg

        self._rpc._rpc_delete_lock(lockid=lockid, pair=pair)
        await self._locks(update, context)

    @authorized_only
    async def _whitelist(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /whitelist
        Shows the currently active whitelist
        :param update: message update
        """
        whitelist = self._rpc._rpc_whitelist()

        if context.args:
            if "sorted" in context.args:
                whitelist["whitelist"] = sorted(whitelist["whitelist"])
            if "baseonly" in context.args:
                whitelist["whitelist"] = [pair.split("/")[0] for pair in whitelist["whitelist"]]

        message = (
            f"Using whitelist <code>{escape(str(whitelist['method']))}</code> "
            f"with {whitelist['length']} pairs\n"
        )
        message += f"<code>{', '.join(whitelist['whitelist'])}</code>"

        logger.debug(message)
        await self._send_msg(message)

    @authorized_only
    async def _blacklist(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /blacklist
        Shows the currently active blacklist
        :param update: message update
        """
        await self.send_blacklist_msg(self._rpc._rpc_blacklist(context.args))

    async def send_blacklist_msg(self, blacklist: dict):
        errmsgs = []
        for error in blacklist["errors"].values():
            errmsgs.append(f"Error: {escape(str(error['error_msg']))}")
        if errmsgs:
            await self._send_msg("\n".join(errmsgs))

        message = f"Blacklist contains {blacklist['length']} pairs\n"
        message += f"<code>{', '.join(blacklist['blacklist'])}</code>"

        logger.debug(message)
        await self._send_msg(message)

    @authorized_only
    async def _blacklist_delete(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /bl_delete
        Deletes pair(s) from current blacklist
        :param update: message update
        """
        await self.send_blacklist_msg(self._rpc._rpc_blacklist_delete(context.args or []))

    @authorized_only
    async def _logs(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /logs
        Shows the latest logs
        :param update: message update
        """
        try:
            limit = int(context.args[0]) if context.args else 10
        except (TypeError, ValueError, IndexError):
            limit = 10
        logs = RPC._rpc_get_logs(limit)["logs"]
        msgs = ""
        for logrec in logs:
            msg = (
                f"<b>{escape(logrec[0])}</b> {escape(logrec[2])}: {escape(logrec[3])} - "
                f"<code>{escape(logrec[4])}</code>"
            )
            if len(msgs + msg) + 10 >= MAX_MESSAGE_LENGTH:
                # Send message immediately if it would become too long
                await self._send_msg(msgs)
                msgs = msg + "\n"
            else:
                # Append message to messages to send
                msgs += msg + "\n"

        if msgs:
            await self._send_msg(msgs)

    @authorized_only
    async def _help(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /help.
        Show commands of the bot
        :param update: message update
        """
        force_enter_text = (
            "<b>/forcelong &lt;pair&gt; [&lt;rate&gt;]:</b> <code>Instantly buys the given pair. "
            "Optionally takes a rate at which to buy "
            "(only applies to limit orders).</code> \n"
        )
        if (
            self._rpc._freqtrade.trading_mode != TradingMode.SPOT
            and self._rpc._freqtrade.strategy.can_short
        ):
            force_enter_text += (
                "<b>/forceshort &lt;pair&gt; [&lt;rate&gt;]:</b> <code>Instantly shorts the given "
                "pair. "
                "Optionally takes a rate at which to sell "
                "(only applies to limit orders).</code> \n"
            )
        message = (
            "<i>Bot Control</i>\n"
            "------------\n"
            "<b>/start:</b> <code>Starts the trader</code>\n"
            "<b>/pause:</b> <code>Pause the new entries for trader, but handles open trades "
            "gracefully</code>\n"
            "<b>/stop:</b> <code>Stops the trader</code>\n"
            "<b>/stopentry:</b> <code>Stops entering, but handles open trades gracefully</code> \n"
            "<b>/forceexit &lt;trade_id&gt;|all:</b> <code>Instantly exits the given trade or all "
            "trades, "
            "regardless of profit</code>\n"
            "<b>/fx &lt;trade_id&gt;|all:</b> <code>Alias to /forceexit</code>\n"
            f"{force_enter_text if self._config.get('force_entry_enable', False) else ''}"
            "<b>/delete &lt;trade_id&gt;:</b> <code>Instantly delete the given trade in the "
            "database</code>\n"
            "<b>/reload_trade &lt;trade_id&gt;:</b> <code>Reload trade from exchange "
            "Orders</code>\n"
            "<b>/cancel_open_order &lt;trade_id&gt;:</b> <code>Cancels open orders for trade. "
            "Only valid when the trade has open orders.</code>\n"
            "<b>/coo &lt;trade_id&gt;|all:</b> <code>Alias to /cancel_open_order</code>\n"
            "<b>/whitelist [sorted] [baseonly]:</b> <code>Show current whitelist. Optionally in "
            "order and/or only displaying the base currency of each pairing.</code>\n"
            "<b>/blacklist [pair]:</b> <code>Show current blacklist, or adds one or more pairs "
            "to the blacklist.</code> \n"
            "<b>/blacklist_delete [pairs]| /bl_delete [pairs]:</b> "
            "<code>Delete pair / pattern from blacklist. Will reset on reload_conf.</code> \n"
            "<b>/reload_config:</b> <code>Reload configuration file</code> \n"
            "<b>/unlock &lt;pair|id&gt;:</b> <code>Unlock this Pair (or this lock id if it's "
            "numeric)</code>\n"
            "<i>Current state</i>\n"
            "------------\n"
            "<b>/show_config:</b> <code>Show running configuration</code> \n"
            "<b>/locks:</b> <code>Show currently locked pairs</code>\n"
            "<b>/balance:</b> <code>Show bot managed balance per currency</code>\n"
            "<b>/balance full:</b> <code>Show account balance per currency</code>\n"
            "<b>/logs [limit]:</b> <code>Show latest logs - defaults to 10</code> \n"
            "<b>/count:</b> <code>Show number of active trades compared to allowed number of "
            "trades</code>\n"
            "<b>/health</b> <code>Show latest process timestamp - defaults to 1970-01-01 "
            "00:00:00</code> \n"
            "<b>/marketdir [long | short | even | none]:</b> <code>Updates the user managed "
            "variable "
            "that represents the current market direction. If no direction is provided </code>"
            "<code>the currently set market direction will be output.</code> \n"
            "<b>/list_custom_data &lt;trade_id&gt; &lt;key&gt;:</b> <code>List custom_data for "
            "Trade ID &amp; Key combo.</code>\n"
            "<code>If no Key is supplied it will list all key-value pairs found for that Trade "
            "ID.</code>\n"
            "<i>Statistics</i>\n"
            "------------\n"
            "<b>/status &lt;trade_id&gt;|[table]:</b> <code>Lists all open trades</code>\n"
            "         <b>&lt;trade_id&gt; :</b> <code>Lists one or more specific trades.</code>\n"
            "                        <code>Separate multiple &lt;trade_id&gt; with a blank "
            "space.</code>\n"
            "         <b>table :</b> <code>will display trades in a table</code>\n"
            "                <code>pending buy orders are marked with an asterisk (*)</code>\n"
            "                <code>pending sell orders are marked with a double asterisk "
            "(**)</code>\n"
            "<b>/entries &lt;pair|none&gt;:</b> <code>Shows the enter_tag performance</code>\n"
            "<b>/exits &lt;pair|none&gt;:</b> <code>Shows the exit reason performance</code>\n"
            "<b>/mix_tags &lt;pair|none&gt;:</b> <code>Shows combined entry tag + exit reason "
            "performance</code>\n"
            "<b>/trades [limit]:</b> <code>Lists last closed trades (limited to 10 by "
            "default)</code>\n"
            "<b>/profit [&lt;n&gt;]:</b> <code>Lists cumulative profit from all finished trades, "
            "over the last n days</code>\n"
            "<b>/profit_long [&lt;n&gt;]:</b> <code>Lists cumulative profit from all finished long "
            "trades, "
            "over the last n days</code>\n"
            "<b>/profit_short [&lt;n&gt;]:</b> <code>Lists cumulative profit from all finished "
            "short trades, "
            "over the last n days</code>\n"
            "<b>/performance:</b> <code>Show performance of each finished trade grouped by "
            "pair</code>\n"
            "<b>/daily &lt;n&gt;:</b> <code>Shows profit or loss per day, over the last n "
            "days</code>\n"
            "<b>/weekly &lt;n&gt;:</b> <code>Shows statistics per week, over the last n "
            "weeks</code>\n"
            "<b>/monthly &lt;n&gt;:</b> <code>Shows statistics per month, over the last n "
            "months</code>\n"
            "<b>/stats:</b> <code>Shows Wins / losses by Sell reason as well as "
            "Avg. holding durations for buys and sells.</code>\n"
            "<b>/help:</b> <code>This help message</code>\n"
            "<b>/version:</b> <code>Show version</code>\n"
        )

        await self._send_msg(message)

    @authorized_only
    async def _health(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /health
        Shows the last process timestamp
        :param update: message update
        """
        health = self._rpc.health()
        message = f"Last process: <code>{health['last_process_loc']}</code>\n"
        message += f"Initial bot start: <code>{health['bot_start_loc']}</code>\n"
        message += f"Last bot restart: <code>{health['bot_startup_loc']}</code>"
        await self._send_msg(message)

    @authorized_only
    async def _version(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /version.
        Show version information
        :param update: message update
        """
        strategy_version = self._rpc._freqtrade.strategy.version()
        version_string = f"{_kv('Version', __version__)}"
        if strategy_version is not None:
            version_string += (
                f"\n<b>Strategy version: </b> <code>{escape(str(strategy_version))}</code>"
            )

        await self._send_msg(version_string)

    @authorized_only
    async def _show_config(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /show_config.
        Show config information
        :param update: message update
        """
        val = RPC._rpc_show_config(
            self._config,
            self._rpc._freqtrade.state,
            can_short=self._rpc._freqtrade.strategy.can_short,
        )

        if val["trailing_stop"]:
            sl_info = (
                f"{_kv('Initial Stoploss', val['stoploss'])}\n"
                f"{_kv('Trailing stop positive', val['trailing_stop_positive'])}\n"
                f"{_kv('Trailing stop offset', val['trailing_stop_positive_offset'])}\n"
                f"{_kv('Only trail above offset', val['trailing_only_offset_is_reached'])}\n"
            )

        else:
            sl_info = f"{_kv('Stoploss', val['stoploss'])}\n"

        if val["position_adjustment_enable"]:
            pa_info = (
                f"<b>Position adjustment:</b> On\n"
                f"{_kv('Max enter position adjustment', val['max_entry_position_adjustment'])}\n"
            )
        else:
            pa_info = "<b>Position adjustment:</b> Off\n"

        await self._send_msg(
            f"{_kv('Mode', 'Dry-run' if val['dry_run'] else 'Live')}\n"
            f"{_kv('Exchange', val['exchange'] + (' (Demo)' if val['demo_trading'] else ''))}\n"
            f"<b>Market: </b> <code>{val['trading_mode']}</code>\n"
            f"{_kv('Stake per trade', f'{val["stake_amount"]} {val["stake_currency"]}')}\n"
            f"{_kv('Max open Trades', val['max_open_trades'])}\n"
            f"{_kv('Minimum ROI', val['minimal_roi'])}\n"
            f"<b>Entry strategy:</b> <pre>{escape(json.dumps(val['entry_pricing']))}</pre>\n"
            f"<b>Exit strategy:</b> <pre>{escape(json.dumps(val['exit_pricing']))}</pre>\n"
            f"{sl_info}"
            f"{pa_info}"
            f"{_kv('Timeframe', val['timeframe'])}\n"
            f"{_kv('Strategy', val['strategy'])}\n"
            f"{_kv('Current state', val['state'])}"
        )

    @authorized_only
    async def _list_custom_data(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /list_custom_data <id> <key>.
        List custom_data for specified trade (and key if supplied).
        :param update: message update
        """
        try:
            if not context.args or len(context.args) == 0:
                raise RPCException("Trade-id not set.")
            trade_id = int(context.args[0])
            key = None if len(context.args) < 2 else str(context.args[1])

            results = self._rpc._rpc_list_custom_data(trade_id, key)
            messages = []
            if len(results) > 0:
                trade_custom_data = results[0]["custom_data"]
                messages.append(
                    "Found custom-data entr" + ("ies: " if len(trade_custom_data) > 1 else "y: ")
                )
                for custom_data in trade_custom_data:
                    lines = [
                        _kv("Key", custom_data["key"]),
                        _kv("Type", custom_data["type"]),
                        _kv("Value", custom_data["value"]),
                        _kv("Create Date", format_date(custom_data["created_at"])),
                        _kv("Update Date", format_date(custom_data["updated_at"])),
                    ]
                    # Filter empty lines using list-comprehension
                    messages.append("\n".join([line for line in lines if line]))
                for msg in messages:
                    if len(msg) > MAX_MESSAGE_LENGTH:
                        msg = "Message dropped because length exceeds "
                        msg += f"maximum allowed characters: {MAX_MESSAGE_LENGTH}"
                        logger.warning(msg)
                    await self._send_msg(msg)
            else:
                message = (
                    f"Didn't find any custom-data entries for Trade ID: <code>{trade_id}</code>"
                )
                message += f" and Key: <code>{escape(key)}</code>." if key is not None else ""
                await self._send_msg(message)

        except RPCException as e:
            await self._send_msg(str(e), parse_mode=ParseMode.MARKDOWN)

    async def _update_msg(
        self,
        query: CallbackQuery,
        msg: str,
        callback_path: str = "",
        reload_able: bool = False,
        parse_mode: str = ParseMode.HTML,
    ) -> None:
        if reload_able:
            reply_markup = InlineKeyboardMarkup(
                [
                    [InlineKeyboardButton("Refresh", callback_data=callback_path)],
                ]
            )
        else:
            reply_markup = InlineKeyboardMarkup([[]])
        msg += f"\nUpdated: {dt_now().ctime()}"
        if not query.message:
            return

        try:
            await query.edit_message_text(
                text=msg, parse_mode=parse_mode, reply_markup=reply_markup
            )
        except BadRequest as e:
            if "not modified" in e.message.lower():
                pass
            else:
                logger.warning("TelegramError: %s", e.message)
        except TelegramError as telegram_err:
            logger.warning("TelegramError: %s! Giving up on that message.", telegram_err.message)

    async def _send_msg(
        self,
        msg: str,
        parse_mode: str = ParseMode.HTML,
        disable_notification: bool = False,
        keyboard: list[list[InlineKeyboardButton]] | None = None,
        callback_path: str = "",
        reload_able: bool = False,
        query: CallbackQuery | None = None,
    ) -> None:
        """
        Send given message (HTML by default)
        :param msg: message
        :param parse_mode: telegram parse mode
        :param disable_notification: send the message silently
        :param keyboard: inline keyboard to attach - defaults to the reply keyboard
        :param callback_path: callback data for the "Refresh" button
        :param reload_able: attach a "Refresh" button (if reload is enabled in the config)
        :param query: callback query - if set, the existing message is updated instead
        """
        reply_markup: InlineKeyboardMarkup | ReplyKeyboardMarkup
        if query:
            await self._update_msg(
                query=query,
                msg=msg,
                parse_mode=parse_mode,
                callback_path=callback_path,
                reload_able=reload_able,
            )
            return
        if reload_able and self._config["telegram"].get("reload", True):
            reply_markup = InlineKeyboardMarkup(
                [[InlineKeyboardButton("Refresh", callback_data=callback_path)]]
            )
        else:
            if keyboard is not None:
                reply_markup = InlineKeyboardMarkup(keyboard)
            else:
                reply_markup = ReplyKeyboardMarkup(self._keyboard, resize_keyboard=True)
        network_retried = False
        flood_retries = 0
        while True:
            try:
                await self._app.bot.send_message(
                    self._config["telegram"]["chat_id"],
                    text=msg,
                    parse_mode=parse_mode,
                    reply_markup=reply_markup,
                    disable_notification=disable_notification,
                    message_thread_id=self._config["telegram"].get("topic_id"),
                )
                return
            except RetryAfter as retry_err:
                if flood_retries >= 3:
                    logger.warning(
                        f"TelegramError: {retry_err.message}! Giving up on that message."
                    )
                    return
                flood_retries += 1
                delay = self._retry_after_seconds(retry_err)
                logger.warning(
                    f"Telegram flood control exceeded, retrying in {delay} seconds "
                    f"(attempt {flood_retries}/3)."
                )
                await asyncio.sleep(delay)
            except NetworkError as network_err:
                # Sometimes the telegram server resets the current connection,
                # if this is the case we send the message again.
                if network_retried:
                    logger.warning(
                        f"TelegramError: {network_err.message}! Giving up on that message."
                    )
                    return
                network_retried = True
                logger.warning(
                    f"Telegram NetworkError: {network_err.message}! Trying one more time."
                )
            except TelegramError as telegram_err:
                logger.warning(f"TelegramError: {telegram_err.message}! Giving up on that message.")
                return

    @staticmethod
    def _retry_after_seconds(retry_err: RetryAfter) -> float:
        """
        Seconds to wait before retrying, as requested by telegram.
        PTB returns int or timedelta (depending on PTB_TIMEDELTA / PTB version).
        :param retry_err: RetryAfter exception raised by telegram
        """
        retry_after = retry_err.retry_after
        if isinstance(retry_after, timedelta):
            return retry_after.total_seconds()
        return float(retry_after)

    @authorized_only
    async def _changemarketdir(self, update: Update, context: CallbackContext) -> None:
        """
        Handler for /marketdir.
        Updates the bot's market_direction
        :param update: message update
        """
        if context.args and len(context.args) == 1:
            new_market_dir_arg = context.args[0]
            old_market_dir = self._rpc._get_market_direction()
            new_market_dir = None
            if new_market_dir_arg == "long":
                new_market_dir = MarketDirection.LONG
            elif new_market_dir_arg == "short":
                new_market_dir = MarketDirection.SHORT
            elif new_market_dir_arg == "even":
                new_market_dir = MarketDirection.EVEN
            elif new_market_dir_arg == "none":
                new_market_dir = MarketDirection.NONE

            if new_market_dir is not None:
                self._rpc._update_market_direction(new_market_dir)
                await self._send_msg(
                    "Successfully updated market direction"
                    f" from <b>{old_market_dir}</b> to <b>{new_market_dir}</b>."
                )
            else:
                raise RPCException(
                    "Invalid market direction provided. \n"
                    "Valid market directions: *long, short, even, none*"
                )
        elif context.args is not None and len(context.args) == 0:
            old_market_dir = self._rpc._get_market_direction()
            await self._send_msg(f"Currently set market direction: <b>{old_market_dir}</b>")
        else:
            raise RPCException(
                "Invalid usage of command /marketdir. \n"
                "Usage: */marketdir [short | long | even | none]*"
            )

    async def _tg_info(self, update: Update, context: CallbackContext) -> None:
        """
        Intentionally unauthenticated Handler for /tg_info.
        Returns information about the current telegram chat - even if chat_id does not
        correspond to this chat.

        :param update: message update
        """
        if not update.message:
            return
        chat_id = update.message.chat_id
        topic_id = update.message.message_thread_id
        user_id = (
            update.effective_user.id if topic_id is not None and update.effective_user else None
        )

        config_lines = ['"enabled": true', '"token": "********"', f'"chat_id": "{chat_id}"']
        if topic_id:
            config_lines.append(f'"topic_id": "{topic_id}"')
            if user_id:
                config_lines.append(f'//"authorized_users": ["{user_id}"]')
        config_str = ",\n    ".join(config_lines)
        msg = (
            "Freqtrade Bot Info:\n"
            f'<pre><code class="language-json">{{\n    {config_str}\n}}</code></pre>'
        )
        try:
            await context.bot.send_message(
                chat_id=chat_id,
                text=msg,
                parse_mode=ParseMode.HTML,
                message_thread_id=topic_id,
            )
        except TelegramError as telegram_err:
            logger.warning("TelegramError: %s! Giving up on that message.", telegram_err.message)
