import os

from confluent_kafka import Producer

import demo_pb2

BROKER = os.environ.get("KAFKA_BROKER", "kafka:9092")


def make_order(order_id, units, quantity, country="US"):
    order = demo_pb2.OrderResult()
    order.order_id = order_id
    order.shipping_address.country = country
    order.shipping_address.street_address = "1 A St"
    item = order.items.add()
    item.item.product_id = "OLJCESPC7Z"
    item.item.quantity = quantity
    item.cost.currency_code = "USD"
    item.cost.units = units
    return order


def main():
    producer = Producer({"bootstrap.servers": BROKER})
    samples = [("demo-legit", 50, 1), ("demo-fraud", 1200, 12)]
    for order_id, units, quantity in samples:
        order = make_order(order_id, units, quantity)
        headers = [("user_id", b"user-1"), ("traceparent", b"00-abc123def456-0000-01")]
        producer.produce("orders", value=order.SerializeToString(), headers=headers)
    producer.flush()
    print(f"published {len(samples)} orders to 'orders'")


if __name__ == "__main__":
    main()
