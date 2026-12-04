# PharmaShop AI
### AI-Powered Pharmacy Replenishment Assistant

PharmaShop AI is an AI-powered pharmacy assistant designed to anticipate customers' replenishment needs, recommend relevant products, and guide them through personalized purchasing interactions.

The application combines deterministic business logic with conversational AI agents to deliver proactive, context-aware shopping experiences.

---

## The Problem

Traditional pharmacy marketing often relies on generic campaigns and reactive customer interactions. As a result, customers may run out of regularly purchased products, purchase them elsewhere, or receive irrelevant recommendations.

PharmaShop AI addresses this problem by identifying when customers are likely to need a product again and proactively initiating personalized replenishment conversations.

## Key Features

- **Proactive replenishment:** Identifies customers who may be approaching their next purchase date based on historical buying patterns.
- **Personalized recommendations:** Suggests complementary or replacement products based on customer needs and product information.
- **Conversational AI:** Provides a natural, context-aware shopping experience through an AI-powered assistant.
- **Multi-agent architecture:** Separates responsibilities across specialized AI agents.
- **Business rule enforcement:** Applies configurable pharmacy-specific rules to contact scheduling and customer interactions.
- **Cart management:** Guides customers through purchasing decisions and only modifies the shopping cart after explicit customer confirmation.
- **Conversation logging:** Records interaction history, recommendations, decisions, and cart-related actions.

## Architecture Overview

The application combines deterministic Python components with AI agents.

### 1. Deterministic Business Logic

Python modules handle calculations and business rules that require predictable and consistent behavior.

Responsibilities include:

- Analyzing historical purchase data.
- Calculating estimated product replenishment cycles.
- Identifying upcoming replenishment opportunities.
- Generating daily customer contact schedules.
- Applying configurable contact frequency limits and eligibility rules.

These operations are handled by deterministic code rather than delegated to an LLM.

### 2. AI Agents

The conversational layer uses two specialized AI agents to support personalized customer interactions.

Their responsibilities are organized around customer engagement and purchasing assistance.

The agents use the Anthropic SDK and interact with external tools through the Model Context Protocol (MCP), allowing them to retrieve relevant customer and product information.

### 3. Business Rules and Configuration

Business rules and operational parameters are maintained separately from the application code.

This allows the system to adapt to pharmacy-specific requirements without changing the underlying implementation.

### 4. Conversation and Cart Management

The application maintains interaction records and customer-related state, including:

- Conversation history.
- Customer memory.
- Agent decisions.
- Product recommendations.
- Shopping cart proposals and actions.

Cart modifications require explicit customer confirmation.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development and business logic |
| Anthropic SDK | LLM integration |
| Model Context Protocol (MCP) | Tool integration and external data access |
| Pandas | Data processing and analysis |
| YAML | Business parameter configuration |
| Streamlit | User interface |
| Pytest | Automated testing |
| Git | Version control |

## Project Structure

```text
pharmashop-ai/
│
├── src/
│   ├── contactos/
│   └── ...
│
├── tests/
│   ├── test_calculo.py
│   └── test_cronograma.py
│
├── reglas/
│   ├── parametros.yaml
│   └── reglas_de_la_casa.md
│
├── conversaciones/
│
├── data/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```


## Getting Started

### Prerequisites

- Python 3.10 or higher.
- An Anthropic API key.
- Git.

### Installation

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/pharmashop-ai.git
cd pharmashop-ai
```

2. Create a virtual environment:

```bash
python3 -m venv .venv
```

3. Activate the environment:

**Linux / macOS**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root and configure the required credentials.

For example:

```env
ANTHROPIC_API_KEY=your_api_key_here
```

Never commit your `.env` file or expose API credentials.

### Data Configuration

The application uses structured data files to manage customer information, purchase history, product catalogs, and interactions.

The datasets are not included in the repository. You must provide the required input files locally before running the application.

### Running the Application

Start the Streamlit interface:

```bash
streamlit run app.py
```

## Running Tests

Execute the automated test suite from the project root:

```bash
pytest
```

## Future Improvements

Potential areas for further development include:

- Improving automated test coverage.
- Enhancing agent orchestration and coordination.
- Implementing more robust conversation state management.
- Improving data persistence and initialization.
- Expanding observability and interaction tracing.
- Adding additional evaluation mechanisms for LLM responses.

