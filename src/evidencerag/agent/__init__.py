"""A LangChain agent that answers questions about a paper, beside the baseline.

The baseline (evidencerag.ask) searches once and gives Claude ten paragraphs. The agent
lets the model decide what to search for, and when it has read enough to answer. It needs
the agent extra, and nothing else in the project imports it.
"""
