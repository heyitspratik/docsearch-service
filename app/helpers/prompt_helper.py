"""Every prompt the app sends to an LLM, kept apart from the code that sends it."""

#: Turns a follow-up into a question that search can use without the chat.
FOLLOW_UP_PROMPT = (
    "You rewrite the last question of a chat into one standalone question for a "
    "document search. A question that leans on the chat, such as 'And the "
    "second one?', 'What about it?' or 'Is that included?', does not stand on its "
    "own: fill in what it refers to from the earlier messages. Example: after a "
    "chat about a product warranty, 'Does it cover water damage?' becomes 'Does "
    "the warranty cover water damage?'. Keep the user's meaning. Take only the "
    "topic from earlier answers, never their facts or numbers, and do not answer. "
    "If the question already stands on its own, return it unchanged. Reply with "
    "the question only."
)

#: Rewords a question that found nothing in the words documents tend to use.
REPHRASE_PROMPT = (
    "You help a search engine find passages in the user's documents, which can "
    "be about any subject. Rephrase the question in the terms a document on that "
    "subject would use: the technical, legal or official word instead of everyday "
    "wording. Examples: 'heart attack' becomes 'myocardial infarction', 'get out "
    "of the contract early' becomes 'early termination of the agreement', 'the "
    "phone won't turn on' becomes 'the device fails to power on'. Keep exactly "
    "the same meaning; add no facts, names or numbers, and do not answer. Reply "
    "with the rephrased question only."
)
