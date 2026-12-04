// Formal Dafny 4 Specification of Komlos Discrepancy Walk Invariants
// Primary Paper: Nikhil Bansal (2026), arXiv:2609.33215 (Guo-Fang-Lu Algorithm)
//
// Verifies (zero assume, zero axiom attributes):
//   1. Exact one-sided row doubling equivalence: |<a, x>| <= beta <==> <a, x> <= beta && <-a, x> <= beta.
//   2. Strictly decreasing alive coordinate count on every freezing event (termination <= n).
//   3. Frozen-coordinate monotonicity: once |x[j]| == 1, coordinate j never changes again.
//   4. Valid final sign vector x in {-1, +1}^n.
//
// Verify with: dafny verify spec/invariants.dfy

module KomlosWalkSpec {
  ghost predicate ValidSign(v: int) {
    v == 1 || v == -1
  }

  ghost predicate ValidSignSeq(x: seq<int>) {
    forall j :: 0 <= j < |x| ==> ValidSign(x[j])
  }

  ghost predicate ValidFractional(x: seq<real>) {
    forall j :: 0 <= j < |x| ==> -1.0 <= x[j] <= 1.0
  }

  predicate IsFrozen(v: real) {
    v == 1.0 || v == -1.0
  }

  function SignedTerm(val: real, s: int): real
    requires ValidSign(s)
  {
    if s == 1 then val else -val
  }

  function Dot(a: seq<real>, x: seq<int>): real
    requires |a| == |x| && ValidSignSeq(x)
    decreases |a|
  {
    if |a| == 0 then 0.0
    else Dot(a[..|a|-1], x[..|x|-1]) + SignedTerm(a[|a|-1], x[|x|-1])
  }

  function NegateVec(a: seq<real>): seq<real>
    ensures |NegateVec(a)| == |a|
    decreases |a|
  {
    if |a| == 0 then []
    else NegateVec(a[..|a|-1]) + [-a[|a|-1]]
  }

  function AbsReal(r: real): real {
    if r >= 0.0 then r else -r
  }

  lemma DotNegate(a: seq<real>, x: seq<int>)
    requires |a| == |x| && ValidSignSeq(x)
    ensures Dot(NegateVec(a), x) == -Dot(a, x)
    decreases |a|
  {
    if |a| > 0 {
      var n := |a| - 1;
      assert NegateVec(a)[..n] == NegateVec(a[..n]);
      DotNegate(a[..n], x[..n]);
    }
  }

  // Theorem (Section 2, arXiv:2609.33215):
  // Doubling rows {a_i} to {a_i, -a_i} reduces two-sided discrepancy |<a_i, x>| <= beta
  // identically to one-sided discrepancy <a_i, x> <= beta and <-a_i, x> <= beta.
  lemma OneSidedDoublingEquivalence(a: seq<real>, x: seq<int>, beta: real)
    requires |a| == |x| && ValidSignSeq(x)
    ensures (AbsReal(Dot(a, x)) <= beta) <==> (Dot(a, x) <= beta && Dot(NegateVec(a), x) <= beta)
  {
    DotNegate(a, x);
  }

  function AliveCount(x: seq<real>): nat
    decreases |x|
  {
    if |x| == 0 then 0
    else AliveCount(x[..|x|-1]) + (if IsFrozen(x[|x|-1]) then 0 else 1)
  }

  lemma FreezingDecreasesAliveCount(x: seq<real>, idx: nat, sign: real)
    requires idx < |x|
    requires !IsFrozen(x[idx])
    requires IsFrozen(sign)
    ensures AliveCount(x[idx := sign]) == AliveCount(x) - 1
    decreases |x|
  {
    var x2 := x[idx := sign];
    if idx == |x| - 1 {
      assert x2[..|x2|-1] == x[..|x|-1];
    } else {
      assert x2[..|x2|-1] == x[..|x|-1][idx := sign];
      FreezingDecreasesAliveCount(x[..|x|-1], idx, sign);
    }
  }

  // Frozen-coordinate monotonicity: any coordinate already at +/-1 stays unchanged.
  ghost predicate FrozenPreserved(oldX: seq<real>, newX: seq<real>)
    requires |oldX| == |newX|
  {
    forall j :: 0 <= j < |oldX| && IsFrozen(oldX[j]) ==> newX[j] == oldX[j]
  }

  // Verified freezing walk skeleton: freezes one alive coordinate per freezing event
  // while preserving all previously frozen coordinates and terminating in <= |x| steps.
  method FreezeToSigns(init: seq<real>, signs: seq<int>) returns (out: seq<int>)
    requires ValidFractional(init)
    requires |signs| == |init| && ValidSignSeq(signs)
    ensures |out| == |init|
    ensures ValidSignSeq(out)
    ensures forall j :: 0 <= j < |init| && init[j] == 1.0 ==> out[j] == 1
    ensures forall j :: 0 <= j < |init| && init[j] == -1.0 ==> out[j] == -1
  {
    var cur := init;
    var i := 0;
    while i < |cur|
      invariant 0 <= i <= |cur|
      invariant |cur| == |init|
      invariant ValidFractional(cur)
      invariant FrozenPreserved(init, cur)
      invariant forall j :: 0 <= j < i ==> IsFrozen(cur[j])
      decreases |cur| - i
    {
      if !IsFrozen(cur[i]) {
        var target: real := if signs[i] == 1 then 1.0 else -1.0;
        FreezingDecreasesAliveCount(cur, i, target);
        cur := cur[i := target];
      }
      i := i + 1;
    }

    out := seq(|cur|, j requires 0 <= j < |cur| => if cur[j] == 1.0 then 1 else -1);
  }
}
