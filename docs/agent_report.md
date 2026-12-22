# Care Agent Report — Tools, Memory & Scenarios (Part E)

All outputs below come directly from running `python -m src.agent` using Parts A–D (`orders_clean.csv`, `models/model_v2.pkl`, `classify_ticket`, `retrieve`, `build_prompt`, and `mock_llm`).

## 1. Explicit Tool-Selection Rule Table

| Priority | Condition (Perceive → Reason) | Tools Called |
| --- | --- | --- |
| 1 | Empty or whitespace-only message | None (polite refusal) |
| 2 | Malformed order ID (fails `^ORD\d{6}$`) | None (polite refusal) |
| 3 | Key-fact question (`remind me`, `my name`, `which order`) | Read `session.key_facts.get(...)` (`[MEMORY]`) |
| 4 | Earlier-turn recall question (`what did I ask earlier`) | `session.recall(query, k=2)` (`[MEMORY]`) |
| 5 | Pure greeting introducing name/city | Save `key_facts`, no tool |
| 6 | Valid order ID present (or remembered order ID for lateness/compensation) | `get_order_details` → stop & refuse if not found; else `check_delay_compensation` + `predict_refund_risk` |
| 7 | All other care / policy questions | `search_policy(query)` |

## 2. Invalid-Input Validation & Refusals

| case | message | tools_called | answer |
| --- | --- | --- | --- |
| Empty message | '' | none (0) | Please enter a message describing your order issue or policy question so I can help. |
| Malformed order ID | 'Where is ORD00026?' | none (0) | Sorry, 'ORD00026' is not a valid order ID. Order IDs must start with ORD followed by exactly 6 digits (for example ORD000266). |
| Unknown valid order ID | 'ORD999999 never reached me' | get_order_details | I could not find order ORD999999 in our records. Please double-check your order ID and try again. |

## 3. Scripted 12-Turn Session Transcript (Aarav from Pune)

Context-window guard: **`MAX_CONTEXT_TOKENS = 150`** whitespace-separated words.

| turn | user_message | answer | tools_called | buffer_tokens | older_dropped | recalled_turns |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Hi Aarav from Pune! I have noted your details. Please share your order ID or policy question. [MEMORY] | none | 26 | No | none |
| 2 | My order ORD000266 was very late. | Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) is eligible for INR 100 wallet credit under P01. Refund risk probability is 0.7562 (high risk). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 62 | No | T1 (0.152) |
| 3 | Will I get any compensation for it? | Order ORD000266 (promised 30 min, actual 134 min, delay 104 min) is eligible for INR 100 wallet credit under P01. Refund risk probability is 0.7562 (high risk). [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 99 | No | T2 (0.113), T1 (0.045) |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 147 | Yes | T2 (0.271), T3 (0.218) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 129 | Yes | T2 (0.240), T3 (0.153) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 136 | Yes | T5 (0.220), T2 (0.135) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 121 | Yes | T2 (0.192), T3 (0.188) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 127 | Yes | T2 (0.188), T7 (0.130) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 137 | Yes | T4 (0.324), T7 (0.307) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 140 | Yes | T7 (0.420), T9 (0.230) |
| 11 | Remind me which order I complained about and what is my name? | From your session memory, your name is Aarav, city is Pune, and the order you complained about is ORD000266. [MEMORY] | none | 131 | Yes | T2 (0.492), T3 (0.188) |
| 12 | What did I ask earlier about changing my number? | Earlier in turn 6 you asked: "How do I change my registered mobile number?" (similarity 0.5552). [MEMORY] | none | 149 | Yes | T6 (0.555), T11 (0.306) |

### Memory Check Notes
- **Turn 3:** Answered from **`key_facts["last_order_id"]`** (`ORD000266`), reporting delay `104 min` and `INR 100` under `P01` even though Turn 3 has no order ID.
- **Turn 11:** Older turns had already been dropped from the 150-token buffer view; answered from **`key_facts`** (`Aarav`, `ORD000266`).
- **Turn 12:** Answered from **vector-memory recall** matching **Turn 6** (`How do I change my registered mobile number?`).

## 4. Eight Single-Message Scenarios (Fresh Session Each)

| # | message | tools_called | compensation | expected | match |
| --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | delay 104, INR 100 (P01) | delay 104, INR 100, policy P01 | Yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | delay 58, INR 50 (P01) | delay 58, INR 50, policy P01 | Yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | delay 30, INR 50 (P01) | delay 30, INR 50, policy P01 | Yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | delay 29, INR 0 (P01) | delay 29, INR 0 | Yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | delay 8, INR 0 (P01) | delay 8, INR 0 | Yes |
| 6 | ORD999999 never reached me | get_order_details | N/A | order not found: only get_order_details called, polite refusal | Yes |
| 7 | Where is ORD00026? | none | N/A | malformed ID rejected, no tool called | Yes |
| 8 | How long does a card refund take? | search_policy | N/A | no order ID, search_policy called, policy P02 cited | Yes |

## 5. Single Agent vs. Multi-Agent Architecture

A single agent is the right design here because the entire workflow shares one small toolset (4 deterministic Python functions), one session memory object, and one policy handbook of 12 sections. Routing every turn through a single `Perceive → Reason → Act → Observe` loop keeps latency low, makes the trace easy to audit, and avoids unnecessary inter-agent handoff overhead. I would split into multiple agents only if the system grew to handle independent, high-volume domains with distinct permissions — for example, a **Triage Agent** (classifies tickets and validates IDs, passing structured intent + `order_id`), an **Order Ops Agent** (executes read-only DB/risk/compensation checks, passing verified facts and INR amounts), and a **Policy & Escalation Agent** (retrieves policy rules, drafts the cited answer, or escalates unresolved cases to human review). That separation would help enforce least-privilege access and independent evaluation once teams own separate subsystems.
