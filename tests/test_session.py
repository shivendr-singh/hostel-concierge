import unittest

from agents import Agent
from agents.items import ToolApprovalItem

from hostel_concierge.session import describe_approval


class ApprovalDescriptionTests(unittest.TestCase):
    def test_booking_approval_includes_app_room_context(self) -> None:
        item = ToolApprovalItem(
            agent=Agent(name="Booking Specialist"),
            raw_item={
                "name": "booking_propose_action",
                "arguments": '{"action":"check-out"}',
                "call_id": "call-123",
            },
        )

        prompt = describe_approval(item, "305")

        self.assertEqual(prompt.approval_id, "call-123")
        self.assertEqual(prompt.description, "Check Out for room 305")

    def test_order_approval_summarizes_items_without_guest_arguments(self) -> None:
        item = ToolApprovalItem(
            agent=Agent(name="Kitchen Specialist"),
            raw_item={
                "name": "kitchen_propose_order",
                "arguments": '{"items":[{"item_id":"coffee","quantity":2}]}',
                "call_id": "call-456",
            },
        )

        prompt = describe_approval(item, "305")

        self.assertEqual(prompt.description, "Kitchen order for room 305: 2 x coffee")


if __name__ == "__main__":
    unittest.main()