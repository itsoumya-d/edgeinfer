// SPDX-License-Identifier: MIT
// Just enough of a DOM to run demo/app.mjs in Node. It knows the elements that
// demo/index.html declares and the few methods the page uses, and it throws on
// an id that the markup does not have.

export class FakeElement {
  constructor(tagName, owner) {
    this.tagName = tagName.toUpperCase();
    this.owner = owner;
    this.children = [];
    this.text = '';
    this.attributes = {};
    this.listeners = {};
    this.className = '';
    this.hidden = false;
    this.disabled = false;
    this.value = '';
    this.styles = {};
    this.style = { setProperty: (name, value) => { this.styles[name] = value; } };
  }
  get textContent() { return this.children.length ? this.children.map((c) => c.textContent).join(' ') : this.text; }
  set textContent(value) { this.children = []; this.text = String(value); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this.text = ''; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  removeAttribute(name) { delete this.attributes[name]; if (name === 'value') this.value = undefined; }
  addEventListener(type, listener) { (this.listeners[type] ??= []).push(listener); }
  focus() { this.owner.activeElement = this; }
  /** Fire an event and wait for whatever the handlers started. */
  async fire(type) {
    if (type === 'click' && this.disabled) return;
    const event = { type, target: this, preventDefault() {} };
    if (type === 'click') this.onclick?.(event);
    await Promise.all((this.listeners[type] ?? []).map((listener) => listener(event)));
  }
}

export class FakeDocument {
  constructor(html) {
    this.byId = new Map();
    this.body = new FakeElement('body', this);
    this.activeElement = this.body;
    const markup = html.replace(/<!--[\s\S]*?-->/g, '').replace(/<script[\s\S]*?<\/script>/g, '');
    for (const [, tag, attributes, text] of markup.matchAll(/<([a-z][a-z0-9]*)\b([^>]*)>([^<]*)/g)) {
      const id = attributes.match(/\bid="([^"]+)"/)?.[1];
      if (!id) continue;
      if (this.byId.has(id)) throw new Error(`duplicate id ${id}`);
      const element = new FakeElement(tag, this);
      element.text = text.trim();
      element.hidden = /\shidden(\s|$)/.test(attributes);
      element.disabled = /\sdisabled(\s|$)/.test(attributes);
      if (tag === 'select') element.value = 'auto';
      this.byId.set(id, element);
    }
  }
  getElementById(id) {
    const element = this.byId.get(id);
    if (!element) throw new Error(`demo/index.html has no element with id "${id}"`);
    return element;
  }
  createElement(tag) { return new FakeElement(tag, this); }
}
