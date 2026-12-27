// SPDX-License-Identifier: MIT
// Forty short notes written for this demo, in the style of a help centre for an
// imaginary shop with an app, a repair desk and a workshop space.

export const PASSAGES = [
  ['forgot-password', 'Forgotten password', 'Choose "Reset password" on the sign-in page. We email a link that works for 30 minutes. If nothing arrives, look in the junk folder first.'],
  ['change-email', 'Change your email address', 'Open Profile, then Contact details. Enter the new address and confirm it from the message we send there. The old address stops working straight away.'],
  ['two-step', 'Two-step verification', 'Add an authenticator app for extra protection. You will type a six-digit code whenever you use a new device. Print the backup codes and store them somewhere dry.'],
  ['close-profile', 'Delete your profile', 'Deletion is permanent and removes your order history, saved lists and reviews. Open Profile, choose Delete, and confirm. Tax records are kept for seven years by law.'],
  ['household', 'Share with your household', 'Up to five people can share one plan. Each person gets separate lists and recommendations, and only the owner can see payment details.'],

  ['duplicate-payment', 'Duplicate payment', 'A second pending amount on a bank statement is usually a temporary authorisation, not a real transaction. It disappears within five working days. Contact us if both amounts settle.'],
  ['change-card', 'Update your card', 'Go to Wallet and choose Replace card. The next renewal uses the new one. We never store the three-digit security number.'],
  ['invoice', 'Invoices for businesses', 'Every order has a PDF invoice with a tax number. Add your company name before you check out, because it cannot be added to an invoice afterwards.'],
  ['cancel-membership', 'Cancel a membership', 'Open Plan and choose End subscription. You keep your benefits until the current period runs out, and nothing more is taken after that date.'],
  ['refund-timing', 'When refunds arrive', 'Refunds go to the original payment method. Cards take three to five working days and bank transfers up to ten.'],
  ['gift-card', 'Gift cards', 'Gift cards are valid for two years and can be split across several orders. They cannot be swapped for cash.'],

  ['missing-delivery', 'Delivery marked as complete but nothing there', 'Check with neighbours and look behind bins or in the porch. If it has not turned up after a day, tell us and we will trace the order with the courier.'],
  ['change-address', 'Change the delivery address', 'You can edit the address until the order is packed, usually about two hours after you place it. After that, ask the courier to redirect it.'],
  ['customs', 'Orders to other countries', 'Import duty is not included in the price. The courier collects it at the door, and the amount depends on the rules where you live.'],
  ['heavy-items', 'Large and heavy items', 'Two people bring furniture to the room you choose and take the packaging away. Measure doorways and stair turns beforehand.'],

  ['return-window', 'Send something back', 'Unused items can be returned within 30 days. Print the free label, tape the box shut and drop it at any collection point.'],
  ['arrived-broken', 'Arrived broken', 'Photograph the item and the box before you throw anything away. We send a replacement the same day and do not need the damaged one back.'],
  ['wrong-size', 'Swap for a different size', 'Exchanges are free the first time. Reserve the new size first, because popular ones sell out while the old one is in transit.'],

  ['will-not-start', 'Tablet will not turn on', 'Charge it for an hour with the supplied cable, then hold the power key for twenty seconds to force a restart. If there is no logo after that, book a repair.'],
  ['battery', 'Battery drains quickly', 'Lower the brightness, switch off background refresh and check which app uses the most energy. Batteries lose about a fifth of their capacity in two years.'],
  ['pairing', 'Connect headphones', 'Hold the button on the earpiece until the light blinks blue, then pick it from the Bluetooth list. Forget the old pairing first if it refuses.'],
  ['stuck-update', 'Update stuck halfway', 'Leave the device plugged in for two hours, since large updates can look frozen. If the bar has still not moved, restart into recovery mode.'],
  ['liquid', 'Spilled liquid on the keyboard', 'Unplug it at once, turn it upside down and leave it for two days. Do not use a hair dryer: heat pushes moisture further in.'],
  ['screen-repair', 'Cracked glass', 'Replacing the front glass takes about an hour at the repair desk. Accidental damage is not covered by the warranty, but the price is fixed.'],

  ['offline', 'Use the app without a connection', 'Save guides to your phone ahead of time and they open in flight mode, in the underground or anywhere else without internet.'],
  ['notifications', 'Too many alerts', 'Pick which alerts you want under Settings. You can mute everything overnight and still let delivery updates through.'],
  ['text-size', 'Make text easier to read', 'The app follows the text size of your phone. There is also a high-contrast theme and a font designed for readers with dyslexia.'],
  ['export-data', 'Download a copy of your data', 'We prepare a file with everything we hold about you: orders, messages and preferences. It is ready within a day and stays available for a week.'],

  ['hours', 'Opening times', 'The shop is open from nine to six on weekdays and ten to four on Saturdays. We close on Sundays and public holidays.'],
  ['pets', 'Animals in the shop', 'Well-behaved pets are welcome on a lead everywhere except the café. Assistance animals may go anywhere.'],
  ['access', 'Step-free access', 'There is a ramp at the side entrance and a lift to every floor. Wheelchairs can be borrowed at the front desk free of charge.'],
  ['lost-property', 'Lost property', 'Found items are kept at the front desk for a month and then given to charity. Describe yours by phone and we will look.'],

  ['bad-weather', 'Outdoor events in bad weather', 'If a storm is forecast, we decide by nine in the morning whether the event goes ahead and text everyone who registered.'],
  ['workshops', 'Book a workshop', 'Evening classes cover woodwork, bike repair and sewing. Places are limited to eight, tools are provided, and beginners are welcome.'],
  ['children', 'Children at workshops', 'Under-twelves need an adult beside them. Ear defenders and small gloves are available, and nobody under sixteen may use the saws.'],

  ['allergens', 'Allergens in our snacks', 'The bars are made in a kitchen that also handles almonds, cashews and groundnuts. Anyone with a nut allergy should avoid them.'],
  ['overwatering', 'Overwatered houseplants', 'Too much water is the usual reason foliage turns pale and drops. Let the top of the soil dry out before you water again, and empty the saucer.'],
  ['wool', 'Wash wool safely', 'Use cool water and a mild detergent, and never wring the garment. Dry it flat on a towel, because hanging stretches the shoulders.'],
  ['descale', 'Descale a coffee machine', 'Run a tank of water with citric acid every two months, then two tanks of clean water. Limescale makes the brew weak and lukewarm.'],
  ['cast-iron', 'Look after a cast-iron pan', 'Wipe it clean while warm, dry it on the hob and rub in a thin film of oil. Rust comes off with coarse salt.'],
].map(([id, title, text]) => ({ id, title, text }));

/**
 * Questions that share no words with the passage that answers them (a test
 * checks that). `answer` is the passage a person would pick; the page scores
 * itself against it and shows the result, misses included.
 */
export const EXAMPLES = [
  { question: "I can't log in anymore", answer: 'forgot-password' },
  { question: 'My parcel never showed up', answer: 'missing-delivery' },
  { question: 'Will it work on a plane?', answer: 'offline' },
  { question: 'Can I bring my dog?', answer: 'pets' },
  { question: 'Why did you charge me twice?', answer: 'duplicate-payment' },
  { question: 'The leaves are going yellow', answer: 'overwatering' },
  { question: 'How do I stop paying every month?', answer: 'cancel-membership' },
  { question: 'Is the picnic still on if it rains?', answer: 'bad-weather' },
];
