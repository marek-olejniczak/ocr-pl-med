// Undo / redo for page edits.
//
// The backend keeps a snapshot of every revision of a page. Undo and redo ask
// it to restore an older snapshot; that restore is itself saved as a new
// revision. So the browser only has to remember which revision to go back to:
//
//   undo stack: revisions from before each edit (the newest on top)
//   redo stack: revisions from before each undo
//
// A new edit clears the redo stack, like in every text editor.

const MAX_STEPS = 50 // the backend keeps 60 snapshots per page

type Stacks = {
  undo: number[]
  redo: number[]
}

export class PageHistory {
  private pages = new Map<string, Stacks>()

  private stacks(pageId: string): Stacks {
    let stacks = this.pages.get(pageId)
    if (stacks === undefined) {
      stacks = { undo: [], redo: [] }
      this.pages.set(pageId, stacks)
    }
    return stacks
  }

  recordEdit(pageId: string, revisionBefore: number): void {
    const stacks = this.stacks(pageId)
    stacks.undo.push(revisionBefore)
    if (stacks.undo.length > MAX_STEPS) {
      stacks.undo.shift()
    }
    stacks.redo = []
  }

  undoTarget(pageId: string): number | null {
    const undo = this.stacks(pageId).undo
    if (undo.length === 0) {
      return null
    }
    return undo[undo.length - 1]
  }

  redoTarget(pageId: string): number | null {
    const redo = this.stacks(pageId).redo
    if (redo.length === 0) {
      return null
    }
    return redo[redo.length - 1]
  }

  // Call after a successful undo; revisionBefore = the page's revision before the undo.
  afterUndo(pageId: string, revisionBefore: number): void {
    const stacks = this.stacks(pageId)
    stacks.undo.pop()
    stacks.redo.push(revisionBefore)
  }

  // Call after a successful redo; revisionBefore = the page's revision before the redo.
  afterRedo(pageId: string, revisionBefore: number): void {
    const stacks = this.stacks(pageId)
    stacks.redo.pop()
    stacks.undo.push(revisionBefore)
  }

  canUndo(pageId: string): boolean {
    return this.stacks(pageId).undo.length > 0
  }

  canRedo(pageId: string): boolean {
    return this.stacks(pageId).redo.length > 0
  }

  // A job replaced the page, so the old steps no longer make sense.
  forget(pageId: string): void {
    this.pages.delete(pageId)
  }
}
