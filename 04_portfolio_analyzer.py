from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import pandas as pd

from event_core import (
    ARTIFACTS_DIR, FUTURE_EVENTS_PATH, INDEX_ASSET, INDEX_SYMBOL, MODEL_V3_PATH, load_bundle,
    load_config, load_constituents, load_prices, predict_event, setup_logging,
)


class PortfolioEventApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Nifty 50 Event Portfolio Outlook")
        self.root.geometry("1050x720")
        self.root.minsize(900, 620)
        self.config = load_config()
        self.logger = setup_logging("nifty50_portfolio_interface")
        self.constituents = load_constituents()
        self.constituent_map = {
            f"{row.Company_Name} ({row.Symbol})": row.Symbol
            for row in self.constituents.itertuples(index=False)
        }
        self.display_to_symbol = self.constituent_map
        self.symbol_to_display = {symbol: display for display, symbol in self.constituent_map.items()}
        try:
            self.model, self.bundle, self.device = load_bundle(
                MODEL_V3_PATH, self.config
            )
        except Exception as exc:
            messagebox.showerror(
                "Model not ready",
                f"Could not load the RTX 3050 event model.\n\n{exc}\n\n"
                "First run 01_preprocess_tune.py and 02_train_transformer.py.",
                parent=root,
            )
            raise
        self.future_events = self._load_future_events()
        self.holdings: dict[str, float] = {}
        self._build_ui()

    def _load_future_events(self) -> pd.DataFrame:
        if not FUTURE_EVENTS_PATH.exists():
            return pd.DataFrame(columns=["event_date", "event_name", "category", "affected_ticker"])
        frame = pd.read_csv(FUTURE_EVENTS_PATH)
        columns = {str(col).strip().casefold(): col for col in frame.columns}
        return pd.DataFrame({
            "event_date": frame[columns["event_date"]],
            "event_name": frame[columns["event_name"]],
            "category": frame[columns["category"]],
            "affected_ticker": frame[columns["affected_ticker"]]
            if "affected_ticker" in columns else "",
        })

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        style.configure("Title.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Nifty 50 Event Portfolio Outlook", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text=(
                "Choose a scheduled event or enter a scenario. The model estimates a five-session "
                "return from historical price responses."
            ),
            wraplength=1000,
        ).pack(anchor="w", pady=(3, 12))

        content = ttk.Frame(outer)
        content.pack(fill="both", expand=True)
        left = ttk.Frame(content, width=390)
        left.pack(side="left", fill="y", padx=(0, 14))
        right = ttk.Frame(content)
        right.pack(side="left", fill="both", expand=True)

        ttk.Label(left, text="Portfolio holdings", style="Section.TLabel").pack(anchor="w")
        form = ttk.Frame(left)
        form.pack(fill="x", pady=(6, 4))
        self.stock_var = tk.StringVar()
        self.stock_box = ttk.Combobox(
            form, textvariable=self.stock_var, values=list(self.constituent_map), state="readonly", width=34
        )
        self.stock_box.pack(side="left", fill="x", expand=True)
        if self.stock_box["values"]:
            self.stock_box.current(0)
        self.quantity_var = tk.StringVar(value="1")
        ttk.Entry(form, textvariable=self.quantity_var, width=9).pack(side="left", padx=(6, 0))
        ttk.Button(form, text="Add", command=self._add_holding).pack(side="left", padx=(6, 0))

        self.holding_tree = ttk.Treeview(
            left, columns=("ticker", "shares"), show="headings", height=9, selectmode="browse"
        )
        self.holding_tree.heading("ticker", text="Nifty 50 stock")
        self.holding_tree.heading("shares", text="Shares")
        self.holding_tree.column("ticker", width=270)
        self.holding_tree.column("shares", width=80, anchor="e")
        self.holding_tree.pack(fill="x", pady=(4, 4))
        ttk.Button(left, text="Remove selected", command=self._remove_holding).pack(anchor="e")

        ttk.Separator(left).pack(fill="x", pady=12)
        ttk.Label(left, text="Future event / scenario", style="Section.TLabel").pack(anchor="w")
        ttk.Label(left, text="Suggested future dates (editable):").pack(anchor="w", pady=(6, 2))
        self.event_choices = [
            f"{row.event_date} | {row.event_name}"
            for row in self.future_events.itertuples(index=False)
        ]
        self.event_choice = tk.StringVar(value=self.event_choices[0] if self.event_choices else "")
        self.event_box = ttk.Combobox(
            left, textvariable=self.event_choice, values=self.event_choices, state="readonly", width=50
        )
        self.event_box.pack(fill="x")
        self.event_box.bind("<<ComboboxSelected>>", self._select_future_event)
        if self.event_choices:
            self.event_box.current(0)

        self.date_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.category_var = tk.StringVar()
        self.affected_var = tk.StringVar(value="All portfolio stocks")
        self._field(left, "Event date (YYYY-MM-DD)", self.date_var)
        self._field(left, "Event name", self.name_var)
        ttk.Label(left, text="Event category").pack(anchor="w", pady=(6, 2))
        categories = [
            "Monetary policy / rates", "Fiscal policy / budget", "Corporate earnings / results",
            "Regulation / market structure", "Geopolitics", "Global macro / trade",
            "Politics / policy", "Market stress / milestone", "Other",
        ]
        ttk.Combobox(left, textvariable=self.category_var, values=categories, width=50).pack(fill="x")
        ttk.Label(left, text="Affected stock (optional)").pack(anchor="w", pady=(6, 2))
        affected_options = ["All portfolio stocks"] + list(self.constituent_map)
        self.affected_box = ttk.Combobox(
            left, textvariable=self.affected_var, values=affected_options, width=50, state="readonly"
        )
        self.affected_box.pack(fill="x")
        ttk.Label(
            left,
            text="Leave this as All portfolio stocks for a broad market event.",
            wraplength=365,
        ).pack(anchor="w", pady=(2, 0))
        self.run_button = ttk.Button(left, text="Estimate portfolio outlook", command=self._run_forecast)
        self.run_button.pack(fill="x", pady=(12, 5))

        ttk.Label(right, text="Estimated returns and portfolio impact", style="Section.TLabel").pack(anchor="w")
        self.results = ttk.Treeview(
            right,
            columns=("ticker", "shares", "price", "return", "direction", "range", "pnl", "support"),
            show="headings",
            height=16,
        )
        headings = {
            "ticker": ("Stock", 70),
            "shares": ("Qty", 42),
            "price": ("Last ₹", 60),
            "return": ("Exp. 5d", 76),
            "direction": ("vs Nifty / Up*", 86),
            "range": ("Est. band", 96),
            "pnl": ("P&L ₹", 72),
            "support": ("Support", 80),
        }
        for column, (heading, width) in headings.items():
            self.results.heading(column, text=heading)
            self.results.column(column, width=width, anchor="e" if column in {"shares", "price", "return", "pnl"} else "w")
        horizontal_scroll = ttk.Scrollbar(right, orient="horizontal", command=self.results.xview)
        self.results.configure(xscrollcommand=horizontal_scroll.set)
        self.results.pack(fill="both", expand=True, pady=(6, 6))
        horizontal_scroll.pack(fill="x")
        self.summary_var = tk.StringVar(value="Add holdings and choose a future event to begin.")
        ttk.Label(right, textvariable=self.summary_var, wraplength=630, justify="left").pack(anchor="w", pady=4)
        self.status_var = tk.StringVar(value=f"Model runs on {self.bundle['metadata']['gpu']['gpu_name']}.")
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w", pady=(10, 0))
        self._select_future_event()

    @staticmethod
    def _field(parent, label: str, variable: tk.StringVar) -> None:
        ttk.Label(parent, text=label).pack(anchor="w", pady=(6, 2))
        ttk.Entry(parent, textvariable=variable, width=55).pack(fill="x")

    def _select_future_event(self, _event=None) -> None:
        selected = self.event_choice.get()
        if not selected:
            return
        try:
            row_index = self.event_choices.index(selected)
        except ValueError:
            return
        row = self.future_events.iloc[row_index]
        self.date_var.set(pd.Timestamp(row["event_date"]).date().isoformat())
        self.name_var.set(str(row["event_name"]))
        self.category_var.set(str(row["category"]))
        ticker = str(row.get("affected_ticker", "") or "").strip().upper()
        if ticker and ticker != "NAN" and ticker.removesuffix(".NS") in self.symbol_to_display:
            self.affected_var.set(self.symbol_to_display[ticker.removesuffix(".NS")])
        else:
            self.affected_var.set("All portfolio stocks")

    def _add_holding(self) -> None:
        try:
            display = self.stock_var.get()
            ticker = self.display_to_symbol[display]
            quantity = float(self.quantity_var.get())
            if not np.isfinite(quantity) or quantity <= 0:
                raise ValueError("Enter a finite number of shares greater than zero.")
            self.holdings[ticker] = self.holdings.get(ticker, 0.0) + quantity
            self._refresh_holdings()
        except (KeyError, ValueError) as exc:
            messagebox.showerror("Invalid holding", str(exc), parent=self.root)

    def _remove_holding(self) -> None:
        selected = self.holding_tree.selection()
        if not selected:
            return
        ticker = selected[0]
        self.holdings.pop(ticker, None)
        self._refresh_holdings()

    def _refresh_holdings(self) -> None:
        for item in self.holding_tree.get_children():
            self.holding_tree.delete(item)
        for ticker, quantity in sorted(self.holdings.items()):
            self.holding_tree.insert(
                "", "end", iid=ticker,
                values=(self.symbol_to_display.get(ticker, ticker), f"{quantity:g}"),
            )

    def _run_forecast(self) -> None:
        if not self.holdings:
            messagebox.showwarning("No holdings", "Add at least one Nifty 50 stock first.", parent=self.root)
            return
        try:
            event_date = pd.Timestamp(self.date_var.get().strip()).date().isoformat()
            if pd.Timestamp(event_date) <= pd.Timestamp.today().normalize():
                raise ValueError("Enter a future event date later than today.")
            event_name = self.name_var.get().strip()
            category = self.category_var.get().strip()
            if not event_name or not category:
                raise ValueError("Enter an event name and category.")
        except Exception as exc:
            messagebox.showerror("Event details needed", str(exc), parent=self.root)
            return

        affected = self.affected_var.get()
        holdings = dict(self.holdings)
        if affected != "All portfolio stocks":
            affected_symbol = self.display_to_symbol.get(affected)
            if affected_symbol not in holdings:
                messagebox.showerror(
                    "Stock not held",
                    "For a company-specific event, the affected stock must be in the entered portfolio.",
                    parent=self.root,
                )
                return
            holdings = {affected_symbol: holdings[affected_symbol]}
        self.run_button.configure(state="disabled")
        self.status_var.set("Refreshing prices and calculating the event scenario…")
        self.root.update_idletasks()
        try:
            symbols = [INDEX_SYMBOL] + [f"{ticker}.NS" for ticker in holdings]
            prices, report = load_prices(
                symbols, self.config, self.logger, refresh=True
            )
            missing = [
                symbol for symbol in symbols
                if symbol not in prices or prices[symbol].empty
            ]
            if missing:
                raise RuntimeError(
                    "Current price history is missing for: " + ", ".join(missing) +
                    ". Check Internet or retry once the provider is reachable."
                )
            forecasts = predict_event(
                event_date, event_name, category, list(holdings),
                config=self.config, prices=prices, model=self.model, bundle=self.bundle,
                device=self.device,
            )
            quantities = []
            for _, row in forecasts.iterrows():
                ticker = str(row["Instrument"])
                quantity = holdings[ticker]
                value = quantity * float(row["Latest_Close"])
                expected_return = float(row["Expected_Return_5_Session_Percent"]) / 100.0
                lower_return = float(row["Estimated_Lower_Return_5_Session_Percent"]) / 100.0
                upper_return = float(row["Estimated_Upper_Return_5_Session_Percent"]) / 100.0
                quantities.append({
                    **row.to_dict(),
                    "Shares": quantity,
                    "Current_Value_INR": value,
                    "Estimated_PnL_INR": value * expected_return,
                    "Lower_Estimated_PnL_INR": value * lower_return,
                    "Upper_Estimated_PnL_INR": value * upper_return,
                })
            result = pd.DataFrame(quantities)
            total_value = float(result["Current_Value_INR"].sum())
            total_pnl = float(result["Estimated_PnL_INR"].sum())
            result["Portfolio_Weight_Percent"] = result["Current_Value_INR"] / total_value * 100
            result.to_csv(ARTIFACTS_DIR / "portfolio_event_forecast_v3.csv", index=False)
            summary = {
                "event_date": event_date,
                "event_name": event_name,
                "category": category,
                "current_portfolio_value_inr": total_value,
                "estimated_five_session_pnl_inr": total_pnl,
                "estimated_five_session_return_percent": total_pnl / total_value * 100,
                "lower_pnl_inr": float(result["Lower_Estimated_PnL_INR"].sum()),
                "upper_pnl_inr": float(result["Upper_Estimated_PnL_INR"].sum()),
                "assets_forecast": len(result),
                "model_gpu": self.bundle["metadata"]["gpu"]["gpu_name"],
                "warning": (
                    "A return estimate from historical event responses is not a guaranteed outcome. "
                    "Stock-specific earnings records in the source are sparse and may have low support."
                ),
                "price_fetch_status": report["Status"].value_counts().to_dict(),
            }
            (ARTIFACTS_DIR / "portfolio_event_forecast_summary_v3.json").write_text(
                json.dumps(summary, indent=2, default=float), encoding="utf-8"
            )
            self._display_results(result, summary)
            self.status_var.set(
                f"Saved portfolio_event_forecast_v3.csv under {ARTIFACTS_DIR}. "
                f"GPU: {self.bundle['metadata']['gpu']['gpu_name']}."
            )
        except Exception as exc:
            self.logger.exception("Portfolio event forecast failed.")
            messagebox.showerror("Forecast failed", str(exc), parent=self.root)
            self.status_var.set("Forecast failed; see logs/nifty50_portfolio_interface.log.")
        finally:
            self.run_button.configure(state="normal")

    def _display_results(self, result: pd.DataFrame, summary: dict) -> None:
        for item in self.results.get_children():
            self.results.delete(item)
        for _, row in result.iterrows():
            ticker = str(row["Instrument"])
            interval = (
                f"{row['Estimated_Lower_Return_5_Session_Percent']:.2f}% to "
                f"{row['Estimated_Upper_Return_5_Session_Percent']:.2f}%"
            )
            support_count = int(row["Training_Examples_For_This_Stock_And_Category"])
            support_label = f"{support_count} (low)" if support_count < 10 else f"{support_count} rows"
            self.results.insert(
                "", "end",
                values=(
                    ticker,
                    f"{row['Shares']:g}",
                    f"{row['Latest_Close']:,.2f}",
                    f"{row['Expected_Return_5_Session_Percent']:+.2f}%",
                    f"{row['Predicted_Direction']} ({row['Up_Score_Uncalibrated'] * 100:.0f}% up*)",
                    interval,
                    f"{row['Estimated_PnL_INR']:+,.2f}",
                    support_label,
                ),
            )
        self.summary_var.set(
            f"{summary['event_name']} on {summary['event_date']}\n"
            f"Current value: ₹{summary['current_portfolio_value_inr']:,.2f} | "
            f"Expected 5-session P&L: ₹{summary['estimated_five_session_pnl_inr']:+,.2f} "
            f"({summary['estimated_five_session_return_percent']:+.2f}%)\n"
            f"Combined approximate return band in rupees: "
            f"₹{summary['lower_pnl_inr']:+,.2f} to ₹{summary['upper_pnl_inr']:+,.2f}\n"
            "Direction is stock excess return versus Nifty 50; *up scores are uncalibrated. "
            "Low-support labels mean few matching historical examples; "
            "this is a scenario estimate, not advice."
        )


def main() -> int:
    root = tk.Tk()
    try:
        PortfolioEventApp(root)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
