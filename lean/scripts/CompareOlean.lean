import Lean

/-! Check whether two Lean object files contain the same kernel declarations,
irrespective of the byte layout of the serialized module. -/
open Lean

def main (args : List String) : IO UInt32 := do
  let [original, rebuilt] := args | throw (IO.userError "Supply two .olean files.")
  let (a, _) ← readModuleData original
  let (b, _) ← readModuleData rebuilt
  let mut index : NameMap ConstantInfo := {}
  for c in b.constants do
    index := index.insert c.name c
  unless a.constants.size == b.constants.size && a.imports == b.imports do
    throw (IO.userError "The imports or the number of declarations differ.")
  for c in a.constants do
    let some other := index.find? c.name | throw (IO.userError s!"Missing declaration {c.name}")
    unless c == other do
      throw (IO.userError s!"Different declaration {c.name}, same type: {c.type == other.type}")
  IO.println s!"All {a.constants.size} kernel declarations, including types and proof terms, agree."
  return 0
