"""The six sample messages from the take-home spec as validated TriageMessage objects."""

from models import TriageMessage

SAMPLE_MESSAGES: list[TriageMessage] = [
    TriageMessage(
        id="msg-001",
        text=(
            "Since about 7am none of our dashboards will load — just an endless spinner. "
            "This is blocking our whole reporting team. Can someone look ASAP?"
        ),
    ),
    TriageMessage(
        id="msg-002",
        text=(
            "I was charged twice for May — two identical $249 charges on the same card. "
            "I only have one subscription. Please refund the duplicate."
        ),
    ),
    TriageMessage(
        id="msg-003",
        text=(
            "Boost your revenue 300%! Book a free strategy call today and get our ebook free. "
            "Reply STOP to unsubscribe."
        ),
    ),
    TriageMessage(
        id="msg-004",
        text=(
            "Love the product. It would save us a ton of time if we could schedule a dashboard "
            "to be emailed to a list of people every Monday at 8am — is that on the roadmap?"
        ),
    ),
    TriageMessage(
        id="msg-005",
        text="How do I invite a teammate to my workspace?",
    ),
    TriageMessage(
        id="msg-006",
        text=(
            "Third time this month the service has gone down during business hours. "
            "My boss is furious. If this happens again we are cancelling and moving to a competitor."
        ),
    ),
]
