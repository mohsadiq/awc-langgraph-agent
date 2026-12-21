"""Generate synthetic Adventure Works Cycles PDFs into data/pdfs/.

Run: uv run --no-project --with reportlab python data/generate_pdfs.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).parent / "pdfs"
OUT.mkdir(exist_ok=True)

styles = getSampleStyleSheet()
TITLE = ParagraphStyle("T", parent=styles["Title"], fontSize=24, spaceAfter=6)
SUB = ParagraphStyle("S", parent=styles["Normal"], fontSize=11, textColor=colors.grey, alignment=1)
H1 = styles["Heading1"]
H2 = styles["Heading2"]
BODY = ParagraphStyle("B", parent=styles["BodyText"], leading=14, spaceAfter=6)
CELL = ParagraphStyle("C", parent=styles["BodyText"], fontSize=9, leading=11)


def p(text):
    return Paragraph(text, BODY)


def bullets(items):
    return ListFlowable([ListItem(p(i), leftIndent=12) for i in items], bulletType="bullet")


def table(rows, widths=None):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    # header cells need white text
    for c in data[0]:
        c.style = ParagraphStyle(
            "H", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold"
        )
    return t


def footer(doc_id):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(
            0.75 * inch,
            0.5 * inch,
            f"Adventure Works Cycles - {doc_id} - Synthetic document for testing",
        )
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    return draw


def build(filename, doc_id, title, story):
    doc = SimpleDocTemplate(
        str(OUT / filename),
        pagesize=letter,
        title=title,
        author="Adventure Works Cycles",
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.85 * inch,
    )
    doc.build(story, onFirstPage=footer(doc_id), onLaterPages=footer(doc_id))
    print("wrote", OUT / filename)


def cover(title, subtitle, doc_id, date):
    return [
        Spacer(1, 1.5 * inch),
        Paragraph("ADVENTURE WORKS CYCLES", SUB),
        Spacer(1, 0.2 * inch),
        Paragraph(title, TITLE),
        Paragraph(subtitle, SUB),
        Spacer(1, 0.3 * inch),
        Paragraph(f"Document {doc_id} &middot; {date}", SUB),
        PageBreak(),
    ]


# 1. Owner's manual ---------------------------------------------------------
def owners_manual():
    s = cover(
        "Bike Owner's Manual",
        "Assembly, fit, and safety for Mountain, Road, and Touring bikes",
        "MAN-001",
        "Revision 4.0, January 2025",
    )
    s += [
        Paragraph("1. Important safety information", H1),
        p(
            "Cycling carries inherent risk. Read this manual fully before your first ride and keep it for reference. "
            "<b>Always wear a properly fitted helmet.</b> Obey local traffic laws and use front and rear lights when riding at night or in low visibility."
        ),
        bullets(
            [
                "Do not exceed the maximum rider-plus-cargo weight: Road 275 lb, Mountain 300 lb, Touring 330 lb.",
                "Check brakes, tires, and quick-releases or thru-axles before every ride.",
                "Do not ride with damaged or cracked components. Replace rather than repair cracked frames, forks, handlebars, stems, or seatposts.",
                "Wet weather doubles braking distance; reduce speed and brake early.",
            ]
        ),
        Paragraph("2. What's in the box", H1),
        p(
            "Your bike ships about 90% assembled and has been tested by an AWC technician. The box contains:"
        ),
        bullets(
            [
                "Bike frame with rear wheel, drivetrain and brakes installed",
                "Front wheel (removed for shipping)",
                "Handlebar and stem (rotated for shipping)",
                "Pedals (left and right, marked L and R)",
                "Seatpost and saddle, tool kit, reflectors, and this manual",
            ]
        ),
        Paragraph("3. Assembly steps", H1),
        table(
            [
                ["Step", "Action", "Torque (Nm)"],
                ["1", "Remove packaging; cut ties, do not cut cables or housings.", "-"],
                [
                    "2",
                    "Rotate the stem to face forward and align it with the front wheel; tighten the face-plate bolts in an X pattern.",
                    "5-6",
                ],
                [
                    "3",
                    "Install the front wheel and close the thru-axle or quick-release. The lever should leave a mark in your palm when closed.",
                    "Thru-axle 12-15",
                ],
                [
                    "4",
                    "Install pedals. Right pedal turns clockwise; left pedal turns counter-clockwise (reverse thread).",
                    "35-40",
                ],
                [
                    "5",
                    "Set saddle height and clamp the seatpost; do not exceed the minimum-insertion line.",
                    "6-8",
                ],
                ["6", "Inflate tires to the recommended pressure and check the brakes.", "-"],
            ],
            [0.6 * inch, 4.8 * inch, 1.4 * inch],
        ),
        Spacer(1, 8),
        p(
            "<i>Note:</i> Carbon-fibre components require a torque wrench. Over-tightening can cause cracks that are not covered by the warranty."
        ),
        PageBreak(),
        Paragraph("4. Fit and adjustment", H1),
        Paragraph("4.1 Saddle height", H2),
        p(
            "With the pedal at its lowest position and your heel on the pedal, your leg should be straight. When you ride with the ball of your foot on the pedal, "
            "your knee will have a slight bend (25-35 degrees)."
        ),
        Paragraph("4.2 Tire pressure guide", H2),
        table(
            [
                ["Bike type", "Tire width", "Recommended pressure (psi)"],
                ["Road", "25-28 mm", "80-110"],
                ["Touring", "32-38 mm", "55-80"],
                ["Mountain (tubed)", "2.1-2.5 in", "25-35"],
                ["Mountain (tubeless)", "2.1-2.5 in", "20-30"],
            ],
            [2 * inch, 2 * inch, 2.8 * inch],
        ),
        Paragraph("4.3 Brakes", H2),
        p(
            "Disc brakes need a bedding-in period: perform 20 firm stops from a moderate speed to make sure pads and rotors are fully matched. "
            "Never touch the rotor after riding; it can be extremely hot. Contaminated pads must be replaced."
        ),
        Paragraph("5. Gears", H1),
        p(
            "Shift only while pedalling. Avoid cross-chaining (large chainring with large cog, or small with small). "
            "If the chain skips or the gears do not shift cleanly, the cable tension or derailleur hanger alignment may need adjustment; visit an AWC service partner."
        ),
        Paragraph("6. Break-in period", H1),
        p(
            "During the first 100 miles, cables stretch and spokes settle. Book a free first-service check at any AWC service partner within 6 weeks of purchase."
        ),
        Paragraph("7. Warranty and support", H1),
        p(
            "Frames carry a lifetime warranty for the original owner; see the Product Warranty Policy (POL-003). "
            "Contact Support: 1-800-555-0100, help@awc.example.com."
        ),
    ]
    build("bike-owners-manual.pdf", "MAN-001", "Bike Owner's Manual", s)


# 2. Product catalog --------------------------------------------------------
def catalog():
    s = cover(
        "2025 Product Catalog",
        "Highlights from the Bikes, Components, Clothing and Accessories ranges",
        "CAT-2025",
        "Spring 2025 edition",
    )
    s += [
        Paragraph("Bikes", H1),
        p(
            "Prices are suggested list prices in USD before discounts and tax. Final prices are shown at checkout."
        ),
        table(
            [
                ["Model", "Type", "Frame", "Gears", "Weight", "List price"],
                [
                    "Mountain-200 Black",
                    "Mountain",
                    "Aluminium, full-suspension",
                    "20",
                    "25.4 lb",
                    "$2,294",
                ],
                [
                    "Mountain-400-W Silver",
                    "Mountain",
                    "Aluminium, hardtail, women's fit",
                    "18",
                    "28.1 lb",
                    "$769",
                ],
                ["Road-150 Red", "Road", "Carbon-fibre", "22", "16.2 lb", "$3,578"],
                ["Road-450 Red", "Road", "Aluminium", "20", "19.6 lb", "$1,457"],
                ["Road-750 Black", "Road", "Aluminium, endurance", "18", "21.0 lb", "$539"],
                ["Touring-1000 Blue", "Touring", "Chromoly steel", "27", "30.2 lb", "$2,384"],
                ["Touring-3000 Yellow", "Touring", "Chromoly steel", "21", "32.0 lb", "$742"],
            ],
            [1.6 * inch, 0.8 * inch, 1.9 * inch, 0.6 * inch, 0.8 * inch, 1.0 * inch],
        ),
        Spacer(1, 10),
        p(
            "<b>Which bike is right for me?</b> Choose a Road bike for speed and fitness on pavement, a Mountain bike for trails and rough surfaces, "
            "and a Touring bike for commuting or loaded multi-day trips with racks and panniers."
        ),
        Paragraph("Components", H1),
        table(
            [
                ["Item", "Description", "List price"],
                ["HL Mountain Frame", "Hand-built butted aluminium, 4 sizes", "$1,350"],
                ["ML Road Wheel", "Alloy rim, 700c, 32 spoke", "$245"],
                ["LL Crankset", "Triple chainring, 170 mm", "$175"],
                ["Front Derailleur", "Braze-on, 3-speed", "$92"],
                ["Hydraulic Disc Brake Set", "Pair, includes rotors 160 mm", "$185"],
            ],
            [2 * inch, 3.6 * inch, 1.2 * inch],
        ),
        PageBreak(),
        Paragraph("Clothing", H1),
        table(
            [
                ["Item", "Features", "Sizes", "List price"],
                [
                    "Long-Sleeve Logo Jersey",
                    "Moisture-wicking polyester, 3 rear pockets",
                    "S-XL",
                    "$49.99",
                ],
                ["Men's Bib-Shorts", "Seamless chamois pad, silicone grippers", "S-XL", "$89.99"],
                ["Women's Mountain Shorts", "Loose fit, zip pocket, padded liner", "S-L", "$69.99"],
                ["Classic Vest", "Windproof front, breathable back", "S-XL", "$63.50"],
                ["Full-Finger Gloves", "Padded palm, touch-screen tips", "S-XL", "$37.99"],
                ["Racing Socks", "Merino blend, reinforced heel", "S-L", "$8.99"],
            ],
            [1.8 * inch, 2.9 * inch, 0.8 * inch, 1.1 * inch],
        ),
        Paragraph("Accessories", H1),
        table(
            [
                ["Item", "Features", "List price"],
                [
                    "Sport-100 Helmet (Red/Blue/Black)",
                    "In-mould construction, 18 vents, adjustable fit",
                    "$34.99",
                ],
                ["Front Light, USB", "800 lumens, 3 modes, up to 20 h flash mode", "$44.99"],
                ["Cable Lock", "1.8 m braided steel, 4-digit combination", "$29.95"],
                ["Hydration Pack, 70 oz", "Insulated reservoir, bite valve", "$54.99"],
                ["Touring Panniers (pair)", "Waterproof roll-top, 26 L each", "$125.00"],
                ["Floor Pump with Gauge", "160 psi max, dual-head", "$34.99"],
                ["Patch Kit / 8 Patches", "Self-adhesive, includes tire levers", "$2.29"],
            ],
            [2.5 * inch, 3.3 * inch, 1.0 * inch],
        ),
        Spacer(1, 10),
        p(
            "<b>Bundle and save:</b> buy any bike with a helmet and a lock and get 10% off, applied automatically in the cart. See the Discount and Pricing Policy (POL-002) for full promotion rules."
        ),
    ]
    build("product-catalog-2025.pdf", "CAT-2025", "2025 Product Catalog", s)


# 3. Wholesale guide --------------------------------------------------------
def wholesale():
    s = cover(
        "Wholesale Partner Program Guide",
        "Terms, pricing tiers, and ordering for authorised retailers",
        "WHL-001",
        "Effective March 2025",
    )
    s += [
        Paragraph("1. Program overview", H1),
        p(
            "The AWC Wholesale Partner Program supplies independent bike shops, corporate fleets, and resellers. Partners receive tiered discounts, "
            "marketing support, and priority warranty handling."
        ),
        Paragraph("2. Partner tiers", H1),
        table(
            [
                [
                    "Tier",
                    "Annual purchase commitment",
                    "Discount off list",
                    "Payment terms",
                    "Extras",
                ],
                [
                    "A",
                    "$250,000 +",
                    "25%",
                    "Net 45",
                    "Dedicated account manager; free freight on orders over $5,000",
                ],
                [
                    "B",
                    "$100,000 - $249,999",
                    "20%",
                    "Net 30",
                    "Co-op marketing fund 2% of purchases",
                ],
                [
                    "C",
                    "Under $100,000",
                    "15%",
                    "Net 30 (approved) / prepay",
                    "Access to partner portal and training",
                ],
            ],
            [0.5 * inch, 1.5 * inch, 1.0 * inch, 1.3 * inch, 2.5 * inch],
        ),
        Spacer(1, 8),
        p(
            "Tier is reviewed every January 1 based on the previous year's net purchases. Volume discounts (5% at 5+ units, 8% at 10+, 12% at 25+ of the same product) "
            "are applied <i>in addition</i> to tier pricing on Accessories and Clothing only. The total discount never drops an item below its price floor."
        ),
        Paragraph("3. Ordering and minimums", H1),
        bullets(
            [
                "Minimum first order: $2,500. Minimum reorder: $750.",
                "Bikes are sold in cartons of 1; clothing in size-run packs of 12; helmets in packs of 6.",
                "Orders are placed through the partner portal, by EDI, or by email to wholesale@awc.example.com.",
                "Order acknowledgements are sent within 1 business day with an expected ship date.",
            ]
        ),
        PageBreak(),
        Paragraph("4. Shipping and freight", H1),
        p(
            "Standard lead time is 5-8 business days. Freight is prepaid and added to the invoice; Tier A partners receive free freight above $5,000. "
            "Partners must inspect deliveries and report damage within 7 days of receipt."
        ),
        Paragraph("5. Returns and warranty", H1),
        bullets(
            [
                "Stock-balancing returns: up to 3% of the previous quarter's purchases, within 60 days, in resaleable condition, with a 15% restocking fee.",
                "Defective products are replaced at no charge under the Product Warranty Policy (POL-003).",
                "Special-order and clearance items are non-returnable.",
            ]
        ),
        Paragraph("6. Brand and advertising rules", H1),
        p(
            "Partners may use AWC logos and imagery supplied in the partner portal. Advertised minimum prices must not be set below the Minimum Advertised Price (MAP), "
            "which is 90% of list price, except during AWC-announced promotions. Repeated MAP violations may lead to suspension."
        ),
        Paragraph("7. Service partner certification", H1),
        p(
            "Partners that employ at least one AWC-certified technician can become an Authorised Service Partner and can carry out warranty repairs. "
            "Certification costs $450 per technician and is valid for 2 years. Authorised partners are reimbursed for warranty labour at $65 per hour."
        ),
        Paragraph("8. Contact", H1),
        p("Wholesale Desk: wholesale@awc.example.com &middot; 1-800-555-0120."),
    ]
    build("wholesale-partner-guide.pdf", "WHL-001", "Wholesale Partner Program Guide", s)


# 4. Service price list -----------------------------------------------------
def service_prices():
    s = cover(
        "Service Center Price List",
        "Tune-ups, repairs and labour rates at AWC service partners",
        "SVC-2025",
        "Valid from April 1, 2025",
    )
    s += [
        Paragraph("1. Tune-up packages", H1),
        table(
            [
                ["Package", "Includes", "Price", "Turnaround"],
                [
                    "Basic Safety Check",
                    "Brake and gear adjustment, bolt check, tire inflation, safety inspection",
                    "$49",
                    "Same day",
                ],
                [
                    "Standard Tune-Up",
                    "Basic Safety Check plus wheel truing, drivetrain clean and lube, cable check",
                    "$119",
                    "2 days",
                ],
                [
                    "Full Overhaul",
                    "Complete strip-down: bearings (hub, headset, bottom bracket) regreased, brake bleed, new cables and housing",
                    "$249",
                    "4-5 days",
                ],
                [
                    "Suspension Fork Service",
                    "Lower-leg service, new seals and oil",
                    "$99",
                    "3 days",
                ],
            ],
            [1.5 * inch, 3.6 * inch, 0.7 * inch, 1.0 * inch],
        ),
        Spacer(1, 6),
        p(
            "Platinum Rewards members receive one free Standard Tune-Up per calendar year. Gold members receive 10% off all labour."
        ),
        Paragraph("2. Common repairs (labour only)", H1),
        table(
            [
                ["Service", "Price"],
                ["Flat tire repair (tube replaced)", "$15"],
                ["Brake pad replacement (per wheel)", "$20"],
                ["Hydraulic brake bleed (per brake)", "$35"],
                ["Chain replacement", "$20"],
                ["Cassette replacement", "$25"],
                ["Derailleur install and adjust", "$30"],
                ["Wheel truing", "$25"],
                ["Bar tape install", "$25"],
                ["Bike assembly (from box)", "$75 (free for Platinum)"],
                ["Bike packing for shipping (box included)", "$65"],
            ],
            [4.5 * inch, 2.3 * inch],
        ),
        PageBreak(),
        Paragraph("3. Warranty work", H1),
        p(
            "Warranty repairs are performed at no charge for parts and labour when the claim has been approved under the Product Warranty Policy (POL-003). "
            "Normal wear items (chains, brake pads, tires, cables) are not covered. Service on bikes that have not been maintained according to the care guide (PRD-001) may be refused."
        ),
        Paragraph("4. Policies", H1),
        bullets(
            [
                "Quotes are valid for 7 days. Additional work found during service will not be carried out without your approval.",
                "Bikes not collected within 30 days of the 'ready' notice are charged a storage fee of $5 per day.",
                "Parts are priced at current list price less any applicable discount; Rewards points are earned on service spend.",
                "Service payment is due on collection. We accept all major credit cards and AWC gift cards.",
                "AWC is not responsible for accessories left on the bike. Remove lights, computers and bags before drop-off.",
            ]
        ),
        Paragraph("5. Booking", H1),
        p(
            "Book online at awc-service.example.com or call your nearest AWC service partner. Walk-in Basic Safety Checks are available subject to capacity."
        ),
    ]
    build("service-center-price-list.pdf", "SVC-2025", "Service Center Price List", s)


if __name__ == "__main__":
    owners_manual()
    catalog()
    wholesale()
    service_prices()
