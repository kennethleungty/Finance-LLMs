# Contribution Guide

This repository tracks real-world LLM implementations in financial services. Contributions are welcome via pull request or issue.

## Submission Guidelines

1. Verify your contribution isn't already listed (updates to existing entries are welcome)
2. Use reputable sources, ideally not behind paywalls
3. Choose the appropriate section:
   - Banking
   - Wealth & Asset Management
   - Capital Markets
   - Payments
   - Insurance
   - Research & Open-Source Models

## Section Placement Rules

**Step 1: Research or sector?**
- Place an entry in a **sector section** if it was built by a named financial institution (bank, insurer, asset manager, exchange, payments firm, financial data provider), **or** deployed at one, **or** offered as a commercial product to financial institutions (e.g., BloombergGPT, PRAGMA, KAI-GPT at Westpac, EXL Insurance LLM).
- Otherwise, place it in **Research & Open-Source Models**: academic papers, open-weight model releases, and community projects with no named financial institution building or deploying them (e.g., FinGPT, FinMA, Trading-R1). Check paper author affiliations, since the description may not name the builder (e.g., XuanYuan 2.0 is by Du Xiaoman Financial, so it stays in Banking).

**Step 2: Which sector?** File by the institution's primary business, not by the use case's topic:
- **Banking**: retail, commercial, corporate, and universal banks; neobanks and digital banks (e.g., Chime, Nubank, Monzo); custodian banks; consumer and mortgage lenders.
- **Wealth & Asset Management**: wealth managers, private banks, asset managers, hedge funds, private equity, robo-advisors.
- **Capital Markets**: investment banks and broker-dealers (e.g., Goldman Sachs, Nomura), trading venues and exchanges, financial data and research providers.
- **Payments**: payment processors, card networks and issuers, corporate card and spend management firms (e.g., Brex), BNPL, payment operations (accounts payable and receivable, treasury and reconciliation).
- **Insurance**: insurers, reinsurers, insurance brokers, and insurance technology vendors.
- A universal bank's firm-wide platform goes in **Banking**. A division-specific deployment goes in that division's sector (e.g., Morgan Stanley Wealth Management → Wealth & Asset Management).

**Step 3: Order.** Within each section, keep entries sorted newest first by date.

## Entry Format

```
| Company/Model Name | Type | Month Year | Brief description | [🔗](https://source_link.com) | [🔗](https://paper_link.com) |
```

Implementation types:
- Enterprise Platform - Organization-wide deployments across multiple business lines
- Integrated Solution - Vendor solutions or cloud services for specific workflows
- Fine-Tuned Model - Domain-specific models pre-trained or fine-tuned on financial data
- Use only these three values (no `Pre-trained`, `-`, or other labels). Off-the-shelf models used via prompting or agent frameworks count as Integrated Solution.

Writing descriptions (1-2 sentences, ~50-70 words):
- Include: company name, technology/LLM used, specific use cases, quantifiable impact
- Focus on measurable results and scale indicators
- Example: "BNY developed Eliza, an enterprise AI platform powered by OpenAI models, enabling 20,000 employees to build AI agents across 125+ live use cases. The platform reduces legal contract review time by 75% for 3,000+ annual vendor agreements."

Review existing README entries for reference, or open an issue for questions.

Thank you for contributing!
